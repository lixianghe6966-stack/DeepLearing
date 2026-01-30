import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from base import BaseTrainer
from utils import inf_loop, MetricTracker
from model.loss import NTXentLoss, SupConLoss

import time

selected_d = {"outs": [], "trg": []}

class Trainer(BaseTrainer):
    """ Trainer class """
    def __init__(self, model, criterion, metric_ftns, optimizer, config, data_loader, fold_id,
                 valid_data_loader=None, class_weights=None):
        super().__init__(model, criterion, metric_ftns, optimizer, config, fold_id)
        self.config = config
        self.data_loader = data_loader
        self.len_epoch = len(self.data_loader)

        self.valid_data_loader = valid_data_loader
        self.do_validation = self.valid_data_loader is not None
        self.lr_scheduler = optimizer
        self.log_step = int(data_loader.batch_size) * 1  # reduce this if you want more logs

        self.train_metrics = MetricTracker('loss', 'wce_loss', 'fl_loss', *[m.__name__ for m in self.metric_ftns])
        self.valid_metrics = MetricTracker('loss', 'wce_loss', 'fl_loss', *[m.__name__ for m in self.metric_ftns])

        self.fold_id = fold_id
        self.selected = 0
        self.class_weights = class_weights
        
        # 用于动态调整损失函数参数
        self.prev_val_accuracy = 0.7  # 初始值
        # Early stopping (monitor val accuracy)
        self.early_stop_patience = 100
        self.min_delta = 0.0
        self.best_val_acc = -float("inf")
        self.no_improve_epochs = 0
        self.stop_training = False

        self.batch_size = 128
        self.temperature = 0.5
        self.feat_dim = 32
        self.use_cosine_similarity = True
        # self.ntxent_loss = NTXentLoss(device=self.device, batch_size=self.batch_size, temperature=self.temperature,
        #                               use_cosine_similarity=self.use_cosine_similarity)
        self.supcon_loss = SupConLoss(temperature=0.1).to(self.device)

    def _train_epoch(self, epoch, total_epochs):
        epoch_t0 = time.perf_counter()

        self.model.train()
        self.train_metrics.reset()
        current_lr = self.optimizer.param_groups[0]["lr"]
        self.logger.info(f"[LR] epoch={epoch} lr={current_lr:.6g}")
        overall_outs = []
        overall_trgs = []

        loss_module = self.criterion

        train_t0 = time.perf_counter()
        for batch_idx, (data, target, _, _) in enumerate(self.data_loader):
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output, z_eeg, z_eog = self.model(data, data, data)
            # output = self.model(data)

            total_loss, wce_loss, fl_loss = loss_module(output, target, self.class_weights, self.device)
            self.train_metrics.update('wce_loss', wce_loss)
            self.train_metrics.update('fl_loss', fl_loss)

            # 算对比损失
            z_eeg = F.normalize(z_eeg, dim=-1)
            z_eog = F.normalize(z_eog, dim=-1)
            # contrast_loss = self.ntxent_loss(z_eeg, z_eog)
            contrast_loss = self.supcon_loss(z_eeg, z_eog, target)
            total_loss = total_loss + 1.0 * contrast_loss

            total_loss.backward()
            self.optimizer.step()

            self.train_metrics.update('loss', total_loss.item())
            for met in self.metric_ftns:
                self.train_metrics.update(met.__name__, met(output, target))

            if batch_idx % self.log_step == 0:
                self.logger.debug('Train Epoch: {} {} Loss: {:.6f} WCE: {:.6f} FL: {:.6f}'.format(
                    epoch,
                    self._progress(batch_idx),
                    total_loss.item(),
                    wce_loss if loss_module is not None else 0,
                    fl_loss if loss_module is not None else 0,
                ))
        train_time = time.perf_counter() - train_t0
        log = self.train_metrics.result()

        val_time = 0.0
        if self.do_validation:
            val_t0 = time.perf_counter()
            val_log, outs, trgs = self._valid_epoch(epoch)
            val_time = time.perf_counter() - val_t0
            log.update(**{'val_' + k: v for k, v in val_log.items()})
            
            # 动态更新损失函数参数（如果使用SSCSleepNetLoss）
            if loss_module is not None and 'accuracy' in val_log:
                current_accuracy = val_log['accuracy']
                # 这里需要获取WCE和FL损失值，可以从训练过程中获取或重新计算
                # 简化处理：使用训练阶段的平均值
                wce_avg = log.get('wce_loss', 0)
                fl_avg = log.get('fl_loss', 0)
                
                # 更新动态参数
                loss_module.update_dynamic_params(
                    current_accuracy=current_accuracy,
                    wce_loss=wce_avg,
                    fl_loss=fl_avg
                )
                
                # 记录当前参数值
                self.logger.debug('Dynamic params: α={:.3f}, γ={:.3f}, λ={:.3f}'.format(
                    loss_module.alpha, loss_module.gamma, loss_module.lambda_val
                ))

            current_val_acc = float(val_log["accuracy"])
            improved = current_val_acc > self.best_val_acc + self.min_delta

            if improved:
                self.best_val_acc = current_val_acc
                self.no_improve_epochs = 0
                selected_d["outs"] = outs
                selected_d["trg"] = trgs
            else:
                self.no_improve_epochs += 1

            self.logger.info(
                f"[EarlyStop] val_acc={current_val_acc:.4f} | "
                f"best={self.best_val_acc:.4f} | "
                f"no_improve={self.no_improve_epochs}/{self.early_stop_patience}"
            )

            if self.no_improve_epochs >= self.early_stop_patience:
                self.stop_training = True
                self.logger.warning(
                    f"Early stopping at epoch {epoch} | best={self.best_val_acc:.4f}"
                )
            if (not torch.isfinite(total_loss)) or (not np.isfinite(wce_loss)) or (not np.isfinite(fl_loss)):
                self.stop_training = True

            overall_outs = list(selected_d["outs"])
            overall_trgs = list(selected_d["trg"])

            # NOTE: THIS part is to reduce the learning rate after 10 epochs to 1e-4
            if epoch == 10:
                for g in self.lr_scheduler.param_groups:
                    g['lr'] = 0.0001

        epoch_time = time.perf_counter() - epoch_t0
        self.logger.debug(
            f"Epoch {epoch}: train {train_time:.2f}s | val {val_time:.2f}s | total {epoch_time:.2f}s"
        )
        return log, overall_outs, overall_trgs

    def _valid_epoch(self, epoch):
        """
        Validate after training an epoch

        :param epoch: Integer, current training epoch.
        :return: A log that contains information about validation
        """
        self.model.eval()
        self.valid_metrics.reset()
        with torch.no_grad():
            outs = np.array([])
            trgs = np.array([])
            for batch_idx, (data, target, _, _) in enumerate(self.valid_data_loader):
                data, target = data.to(self.device), target.to(self.device)
                output, _, _ = self.model(data, data, data)
                # output = self.model(data)

                total_loss, wce_loss, fl_loss = self.criterion(output, target, self.class_weights, self.device)
                self.valid_metrics.update('wce_loss', wce_loss)
                self.valid_metrics.update('fl_loss', fl_loss)

                self.valid_metrics.update('loss', total_loss.item())
                for met in self.metric_ftns:
                    self.valid_metrics.update(met.__name__, met(output, target))

                preds_ = output.data.max(1, keepdim=True)[1].cpu()

                outs = np.append(outs, preds_.cpu().numpy())
                trgs = np.append(trgs, target.data.cpu().numpy())

        return self.valid_metrics.result(), outs, trgs

    def _progress(self, batch_idx):
        base = '[{}/{} ({:.0f}%)]'
        if hasattr(self.data_loader, 'n_samples'):
            current = batch_idx * self.data_loader.batch_size
            total = self.data_loader.n_samples
        else:
            current = batch_idx
            total = self.len_epoch
        return base.format(current, total, 100.0 * current / total)