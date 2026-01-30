import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SSCSleepNetLoss(nn.Module):

    def __init__(self, class_weights=None, device='cuda', epsilon=1.0, mode='poly1'):
        super(SSCSleepNetLoss, self).__init__()
        self.device = device
        self.mode = mode
        
        # -------------------------------------------------------
        # 1. 处理 epsilon (支持 标量 或 列表)
        # -------------------------------------------------------
        if isinstance(epsilon, (list, tuple, np.ndarray)):
            # 如果是列表，转为 Tensor 并存入 device
            self.epsilon = torch.tensor(epsilon, dtype=torch.float32).to(self.device)
        else:
            # 如果是标量，转为 float
            self.epsilon = float(epsilon)

        # -------------------------------------------------------
        # 2. 处理 class_weights
        # -------------------------------------------------------
        if class_weights is not None:
            if isinstance(class_weights, (list, tuple, np.ndarray)):
                self.class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            elif isinstance(class_weights, torch.Tensor):
                self.class_weights = class_weights.to(self.device)
            else:
                self.class_weights = None
        else:
            self.class_weights = None

        # 兼容性属性
        self.alpha = 0.0
        self.gamma = 0.0
        self.lambda_val = 0.0 

    def poly1_cross_entropy(self, logits, target):
        """
        Poly-1 Cross Entropy Loss 实现
        包含 Label Smoothing 和 Adaptive Epsilon
        """
        # 确保 logits 是 Tensor
        if not isinstance(logits, torch.Tensor):
             if isinstance(logits, (tuple, list)):
                 logits = logits[0]
             else:
                 raise TypeError(f"Expected logits to be Tensor, but got {type(logits)}")

        # -----------------------------------------------------------
        # 关键修改 1: 引入 Label Smoothing (0.1) 防止对噪声过拟合
        # -----------------------------------------------------------
        ce_loss = F.cross_entropy(
            logits, 
            target, 
            weight=self.class_weights, 
            reduction='none',
            label_smoothing=0.1 
        )

        # 计算预测概率 Pt
        probs = F.softmax(logits, dim=-1)
        pt = probs.gather(1, target.view(-1, 1)).view(-1)

        # -----------------------------------------------------------
        # 关键修改 2: 处理自适应 Epsilon
        # -----------------------------------------------------------
        if isinstance(self.epsilon, torch.Tensor):
            # 如果 epsilon 是 Tensor (e.g. [0, 1, 1, 1, 1])
            # 根据 target 取出对应的 epsilon 值
            epsilon_sample = self.epsilon[target]
        else:
            # 标量情况
            epsilon_sample = self.epsilon

        # Poly-1 公式: CE + epsilon * (1 - Pt)
        poly1_loss = ce_loss + epsilon_sample * (1 - pt)

        return poly1_loss.mean()

    def update_dynamic_params(self, current_accuracy, wce_loss, fl_loss):
        pass

    def forward(self, output, target, class_weights=None, device=None):

        if device is not None:
            self.device = device
            # 如果 epsilon 是 tensor，也要确保在正确的 device 上
            if isinstance(self.epsilon, torch.Tensor):
                self.epsilon = self.epsilon.to(device)
        
        # 优先使用 Trainer 传入的 weights (如有)
        if class_weights is not None:
            if isinstance(class_weights, (list, tuple, np.ndarray)):
                self.class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            else:
                self.class_weights = class_weights.to(self.device)

        # 处理 Tuple 输出
        logits = output
        if isinstance(output, (tuple, list)):
            logits = output[0]

        # 计算 Loss
        loss_val = 0.0
        if self.mode == 'poly1':
            # 注意：epsilon 已经存储在 self.epsilon 中
            loss_val = self.poly1_cross_entropy(logits, target)
        else:
            # 兼容普通 CE
            loss_val = F.cross_entropy(logits, target, weight=self.class_weights, label_smoothing=0.1)

        # 返回 (Tensor, float, float)
        return loss_val, loss_val.item(), 0.0

# 外部接口
def ssc_sleepnet_loss(output, target, classes_weights, device):
    loss_fn = SSCSleepNetLoss(class_weights=classes_weights, device=device, epsilon=2.0, mode='poly1')
    return loss_fn(output, target)

# NTXentLoss 保持不变
class NTXentLoss(torch.nn.Module):
    def __init__(self, device, batch_size, temperature, use_cosine_similarity):
        super(NTXentLoss, self).__init__()
        self.batch_size = batch_size
        self.temperature = temperature
        self.device = device
        self.softmax = torch.nn.Softmax(dim=-1)
        self.mask_samples_from_same_repr = self._get_correlated_mask().type(torch.bool)
        self.similarity_function = self._get_similarity_function(use_cosine_similarity)
        self.criterion = torch.nn.CrossEntropyLoss(reduction="sum")

    def _get_similarity_function(self, use_cosine_similarity):
        if use_cosine_similarity:
            self._cosine_similarity = torch.nn.CosineSimilarity(dim=-1)
            return self._cosine_simililarity
        else:
            return self._dot_simililarity

    def _get_correlated_mask(self):
        diag = np.eye(2 * self.batch_size)
        l1 = np.eye((2 * self.batch_size), 2 * self.batch_size, k=-self.batch_size)
        l2 = np.eye((2 * self.batch_size), 2 * self.batch_size, k=self.batch_size)
        mask = torch.from_numpy((diag + l1 + l2))
        mask = (1 - mask).type(torch.bool)
        return mask.to(self.device)

    @staticmethod
    def _dot_simililarity(x, y):
        v = torch.tensordot(x.unsqueeze(1), y.T.unsqueeze(0), dims=2)
        return v

    def _cosine_simililarity(self, x, y):
        v = self._cosine_similarity(x.unsqueeze(1), y.unsqueeze(0))
        return v

    def forward(self, zis, zjs):
        representations = torch.cat([zjs, zis], dim=0)
        similarity_matrix = self.similarity_function(representations, representations)
        l_pos = torch.diag(similarity_matrix, self.batch_size)
        r_pos = torch.diag(similarity_matrix, -self.batch_size)
        positives = torch.cat([l_pos, r_pos]).view(2 * self.batch_size, 1)
        negatives = similarity_matrix[self.mask_samples_from_same_repr].view(2 * self.batch_size, -1)
        logits = torch.cat((positives, negatives), dim=1)
        logits /= self.temperature
        labels = torch.zeros(2 * self.batch_size).to(self.device).long()
        loss = self.criterion(logits, labels)
        return loss / (2 * self.batch_size)