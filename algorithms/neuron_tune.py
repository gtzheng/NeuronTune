import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch.nn.functional as F
from data.embed_dataset import EmbedDataset
from utils import AverageMeter, BestMetric, Timer, time_str, log
from config import *
from .utils import init_optimizer, init_scheduler
from data.embed_dataset import EmbedDataset, EmbedSampler, collate_fn
from data.data_utils import IdxDataset
from functools import partial
from .register import register_algorithm
from .algorithm import Algorithm
from models.classifier import Classifier, MaskedClassifier

@register_algorithm("neuron-tune")
class NeuronTune(Algorithm):
    def __init__(self, config):
        super(NeuronTune, self).__init__(config)
        self._init_model()
        self._init_training()
        
    def _init_model(self):
        self.n_classes = self.datasets["train"].n_classes
        self.device = f"cuda:{self.config.gpu}"
        self.model = MaskedClassifier(self.config.backbone, self.n_classes, pretrained=self.config.pretrained)

        if self.config.check_point:
            log(f"loading the model checkpoint from {self.config.erm_model}")
            if len(self.config.erm_model) > 0:
                log(f"ignoring the ERM trained model from {self.config.erm_model}")
            saved_dict = self.load_check_point(self.config.check_point)
            self.model.load_state_dict(saved_dict["model_sd"],strict=False)
        
        if len(self.config.check_point) == 0 and len(self.config.erm_model) > 0:
            log(f"loading the ERM trained model from {self.config.erm_model}")
            saved_dict = self.load_check_point(self.config.erm_model)
            self.model.load_state_dict(saved_dict["model_sd"],strict=False)

        self.model.to(self.device)

    def _init_training(self):
        self.optimizer_cls = init_optimizer(self.model.fc, self.config.optimizer_cls, self.config.optimizer_cls_kwargs)
        self.scheduler_cls = None
      
        self.criterion = torch.nn.CrossEntropyLoss()
        if self.config.split_val < 1.0:
            self.sel_metrics = [("embed_val_subset2_acc", True), ("embed_val_subset2_worst_cls_acc", True), ("embed_val_subset2_worst_group_acc", True), ("embed_val_subset2_avg_cls_diff", False), ("sfit", True)]
        else:
            self.sel_metrics = [("embed_val_acc", True), ("embed_val_worst_cls_acc", True), ("embed_val_worst_group_acc", True), ("embed_val_avg_cls_diff", False), ("sfit", True)]
        self.best_meters = {m:BestMetric(max_val) for m, max_val in self.sel_metrics}


    def cal_spurious_scores(self, dataset : EmbedDataset, pred_res_all: np.array):
        """
        Calculate spuriousness scores for each dimension of latent embeddings

        :param dataset: the embedding dataset used for calculating spuriousness score
        :param pred_probs: prediction probabilities

        :return all_scores: spuriousness scores of latent embedding dimensions for each class
        """
        dataset.spurious_scores = None
        labels = dataset.y_array
        all_scores = []
        for c in range(dataset.n_classes):
            # pred_res = np.argmax(pred_probs[labels==c],axis=1)
            pred_res = pred_res_all[labels==c]
            cls_embeds = abs(dataset.embeddings[labels == c])
            scores = []
            for dim_idx in range(cls_embeds.shape[1]):
                cor_embeds = cls_embeds[:,dim_idx][pred_res==c]
                cor_median = np.median(cor_embeds) if len(cor_embeds) > 0 else 0
                
                mis_embeds = cls_embeds[:,dim_idx][pred_res!=c]
                mis_median = np.median(mis_embeds) if len(mis_embeds) > 0 else cor_median
                score = mis_median - cor_median
                scores.append(score)
            all_scores.append(np.array(scores))
        return all_scores


    def identify_spu_dims(self, embed_set : EmbedDataset, threshold : float = 0.0):
        """
        Identify spurious dimensions based on spuriousness scores
        """
        embed_train_loader = DataLoader(embed_set, shuffle=False, batch_size=self.config.batch_size, pin_memory=True, num_workers=self.config.num_workers)
        pred_res = []
        with torch.no_grad():
            for batch in tqdm(embed_train_loader, leave=False):
                x, y, g, p = batch
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model.fc(x)
                res = (torch.argmax(logits, dim=-1) == y).float()
                pred_res.append(res.cpu())
        pred_res = torch.cat(pred_res).numpy()
        n_classes = embed_set.n_classes
        scores_spu = self.cal_spurious_scores(embed_set, pred_res)
        all_spu_dims = []
        spu_dims = []
        for c in range(n_classes):
            scores = scores_spu[c]
            spu_indexes = np.arange(len(scores))[scores > threshold]
            spu_dims.append(spu_indexes)
            all_spu_dims.append(spu_indexes)

        all_spu_dims = np.unique(np.concatenate(all_spu_dims))
        return spu_dims, all_spu_dims, scores_spu

    def cal_sfit(self, spu_scores, spu_dims):
        all_spu_scores = []
        for i in range(len(spu_dims)):
            scores = abs(spu_scores[i])
            if len(scores) > 0:
                all_spu_scores.append(scores)
        all_spu_scores = np.concatenate(all_spu_scores)
        sfit = (all_spu_scores).sum() if len(all_spu_scores) > 0 else 0
        return sfit
    def train(self, output_dir, split):
        timer = Timer()
        self.output_dir = output_dir
        self.train_split = split
        embed_loaders = self.get_embed_loaders(split)
        train_loader = embed_loaders[self._get_split(split)]

        spu_dims, all_spu_dims, spu_scores = self.identify_spu_dims(self.datasets[self._get_split(self.config.identify_split)], self.config.threshold)
        log(f"number of biased dimensions: {len(all_spu_dims)} ({len(all_spu_dims)/len(spu_scores[0])})")
        for epoch in range(self.config.epoch*2):
            if self.config.last_layer:
                self.model.eval()
                self.model.fc.train()
            else:
                self.model.train()

            if not self.config.no_mask:
                masks = torch.ones_like(self.model.fc.weight.data)
                for i in range(len(masks)):
                    masks[i, all_spu_dims] = 0.0
                self.model.update_mask(masks)

            if self.scheduler_cls:
                curr_lr = self.scheduler_cls.get_last_lr()[0]
            else:
                curr_lr = self.config.optimizer_cls_kwargs["lr"]

            epoch_meters = {k:AverageMeter() for k in ["loss", "acc"]}
            for batch in tqdm(train_loader, desc=split, leave=False):
                x, y, g, a = batch
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer_cls.zero_grad()
                logits = self.model.fc(x)
                loss = self.criterion(logits, y)
                loss.backward()
                self.optimizer_cls.step()

                epoch_meters["loss"].update(loss.item(), x.size(0))
                acc = (torch.argmax(logits, dim=-1) == y).sum() / len(y)
                epoch_meters["acc"].update(acc.item(), len(y))

            if self.scheduler_cls:
                self.scheduler_cls.step() 
            
            if epoch % 2 == 0:
                
                if self.config.split_val < 1.0:
                    val_split = self._get_split("val_subset2")
                else:
                    val_split = self._get_split("val")
                result_dict = self.evaluate(val_split)
                spu_dims, all_spu_dims, spu_scores = self.identify_spu_dims(self.datasets[self._get_split(self.config.identify_split)], self.config.threshold)
                sfit = self.cal_sfit(spu_scores, spu_dims)
                result_dict["sfit"] = sfit
                result_dict_test = self.evaluate(self._get_split("test"))
                result_dict.update(result_dict_test)
                for metric, _ in self.sel_metrics:
                    if self.best_meters[metric].add(result_dict[metric]):
                        self.save(epoch//2, self.best_meters[metric].get(), os.path.join(output_dir, f"best_{metric}_model.pt"))
                train_state = {k:epoch_meters[k].avg for k in epoch_meters}
                msg = ', '.join([f"{k}:{v:.6f}" for k,v in train_state.items()])
                msg += ', '
                msg += ', '.join([f"{k}:{v:.6f}" for k,v in result_dict.items()])
                elapsed_time = timer.t()
                est_all_time = elapsed_time / (epoch+1) * self.config.epoch
                log(f"[Epoch {epoch//2}] {msg} sfit:{sfit:.6f}, lr:{curr_lr:.6f} ({time_str(elapsed_time)}/{time_str(est_all_time)})")

            if self.config.save_freq > 0 and epoch//2 % self.config.save_freq == 0:
                self.save(epoch//2, self.best_meters[self.sel_metrics[0][0]].get(), os.path.join(output_dir, f"model_epoch{epoch//2}.pt"))

        self.save(epoch//2, self.best_meters[self.sel_metrics[0][0]].get(), os.path.join(output_dir, "latest_model.pt"))
       
    
    def save(self, epoch, sel_metric, file_path):
        save_dict = {}
        save_dict["model_sd"] = self.model.state_dict()
        save_dict["sel_metric"] = sel_metric
        save_dict["config"] = self.config
        save_dict["optimizer"] = self.optimizer_cls.state_dict()
        save_dict["scheduler"] = self.scheduler_cls.state_dict() if self.scheduler_cls else None
        save_dict["epoch"] = epoch
        torch.save(save_dict, file_path)
    

    def test(self, output_dir, split=["test"], result_path=""):
        model_info = f"neurontune {self.config.dataset} {self.config.backbone} {self.config.train_split} train_ratio:{self.config.split_train:.2f} val_ratio:{self.config.split_val:.2f}  class_balanced:{self.config.class_balanced} group_balanced:{self.config.group_balanced} threshold:{self.config.threshold:.6f}  seed:{self.config.seed}"
        if len(result_path) > 0:
            with open(result_path, "a") as fout:
                fout.write(model_info)
                fout.write('\n')
        model_paths = []
        for metric, _ in self.sel_metrics:
            model_path = os.path.join(output_dir, f"best_{metric}_model.pt")
            model_paths.append((model_path,metric))
        model_paths.append((os.path.join(output_dir, "latest_model.pt"),"latest"))
        for model_path, metric in model_paths:
            saved_dict = self.load_check_point(model_path)
            model_dict = saved_dict["model_sd"]
            sel_metric_val = saved_dict["sel_metric"]
            self.model.load_state_dict(model_dict)
            for sp in split:
                results = self.evaluate("embed_"+sp)
                result_str = f"[{sp} ({metric}:{sel_metric_val:.6f})]: " + ', '.join([f"{k}:{results[k]:.6f}" for k in results])
                log(result_str) 
                if len(result_path) > 0:
                    with open(result_path, "a") as fout:
                        fout.write(result_str)
                        fout.write('\n')
           



    


