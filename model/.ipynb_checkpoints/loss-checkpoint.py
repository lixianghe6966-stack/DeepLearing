import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import numpy as np

class SSCSleepNetLoss(nn.Module):
    """
    自适应对比损失函数，包含：
    1. 加权交叉熵损失 (Weighted Cross-Entropy Loss)
    2. 动态焦点损失 (Dynamic Focal Loss)
    3. 动态参数 λ 调节
    """
    def __init__(self, class_weights=None, device='cuda'):
        super(SSCSleepNetLoss, self).__init__()
        self.device = device
        self.class_weights = class_weights

        self.alpha = 1.0  # 焦点损失权重
        self.gamma = 0.5   # 焦点损失调节因子
        self.lambda_val = 0.3  # WCE 和 FL 的平衡参数
        
    def weighted_cross_entropy(self, output, target, class_weights):
        """
        加权交叉熵损失
        output: [batch_size, num_classes]
        target: [batch_size]
        class_weights: [num_classes] or list
        """
        if class_weights is not None:
            weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
        else:
            weights = None
            
        ce_loss = F.cross_entropy(output, target, weight=weights, reduction='none')
        return ce_loss.mean()
    
    def focal_loss(self, output, target, alpha=None, gamma=None):
        """
        动态焦点损失
        output: [batch_size, num_classes]
        target: [batch_size]
        """
        if alpha is None:
            alpha = self.alpha
        if gamma is None:
            gamma = self.gamma

        ce_loss = F.cross_entropy(output, target, weight=self.class_weights, reduction='none')
        
        # 获取预测概率
        p = torch.softmax(output, dim=1)
        p_t = p[torch.arange(p.size(0)), target]
        
        # 焦点损失公式: FL = -alpha * (1-p_t)^gamma * log(p_t)
        focal_weight = alpha * (1 - p_t) ** gamma
        focal_loss = focal_weight * ce_loss
        
        return focal_loss.mean()

    def focal_loss_topp(self, output, target, alpha=None, gamma=None, top_p=0.7):
        """
            新版 Focal Loss + top-p 难例挖掘
            FL_i = α * (γ ** p_t_i) * CE_i
            然后对 FL_i 做 top-p（按难度 mass 截断）
        """
        if alpha is None:
            alpha = self.alpha
        if gamma is None:
            gamma = self.gamma
        if top_p is None:
            top_p = self.top_p

        ce_loss = F.cross_entropy(output, target, weight=self.class_weights, reduction='none')

        probs = torch.softmax(output, dim=1)  # [B, C]
        idx = torch.arange(output.size(0), device=self.device)
        p_t = probs[idx, target]
        p_t = torch.clamp(p_t, 1e-8, 1.0)

        fl_per_sample = alpha * (gamma ** p_t) * ce_loss  # [B]

        # ====== top-p 难例挖掘 ====== #
        B = fl_per_sample.size(0)

        # 全 0 的极端情况，退化成 mean
        total = fl_per_sample.sum()
        if total.item() == 0:
            return fl_per_sample.mean()

        sorted_vals, _ = torch.sort(fl_per_sample, descending=True)  # [B]

        # 将 FL_i 归一化成“难度概率”
        weights = sorted_vals / total
        cum_weights = torch.cumsum(weights, dim=0)

        # 选出 cumulative <= top_p 的前 n 个
        mask = cum_weights <= top_p
        if not mask.any():
            n = 1  # 至少保留一个样本
        else:
            # 最后一个 True 的下标 +1 就是数量
            n = mask.nonzero(as_tuple=False)[-1].item() + 1

        selected = sorted_vals[:n]      # [n]
        loss = selected.mean()

        return loss

    def update_dynamic_params(self, current_accuracy, wce_loss, fl_loss):
        return self.alpha, self.gamma, self.lambda_val
    
    def forward(self, output, target, class_weights=None, device=None):
        """ Total loss = (1-λ) * WCE + λ * FL """
        if device is not None:
            self.device = device
        
        if class_weights is None:
            class_weights = self.class_weights

        wce_loss = self.weighted_cross_entropy(output, target, class_weights)
        # fl_loss = self.focal_loss(output, target, self.alpha, self.gamma)
        fl_loss = self.focal_loss_topp(output, target, self.alpha, self.gamma)

        # 组合损失（按论文公式(1)）
        total_loss = (1 - self.lambda_val) * wce_loss + self.lambda_val * fl_loss
        
        return total_loss, wce_loss.item(), fl_loss.item()


# 保持原有函数（用于向后兼容）
def weighted_CrossEntropyLoss(output, target, classes_weights, device):
    """
    原有的加权交叉熵损失函数（保持兼容性）
    """
    cr = nn.CrossEntropyLoss(weight=torch.tensor(classes_weights).to(device))
    return cr(output, target)

# 创建新损失函数的便捷函数
def ssc_sleepnet_loss(output, target, classes_weights, device):
    """
    使用SSC-SleepNet损失函数的便捷接口
    """
    loss_fn = SSCSleepNetLoss(class_weights=classes_weights, device=device)
    total_loss, wce_loss, fl_loss = loss_fn(output, target, classes_weights, device)
    return total_loss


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
        # x shape: (N, 1, C)
        # y shape: (1, C, 2N)
        # v shape: (N, 2N)
        return v

    def _cosine_simililarity(self, x, y):
        # x shape: (N, 1, C)
        # y shape: (1, 2N, C)
        # v shape: (N, 2N)
        v = self._cosine_similarity(x.unsqueeze(1), y.unsqueeze(0))
        return v

    def forward(self, zis, zjs):
        representations = torch.cat([zjs, zis], dim=0)

        similarity_matrix = self.similarity_function(representations, representations)

        # filter out the scores from the positive samples
        l_pos = torch.diag(similarity_matrix, self.batch_size)
        r_pos = torch.diag(similarity_matrix, -self.batch_size)
        positives = torch.cat([l_pos, r_pos]).view(2 * self.batch_size, 1)

        negatives = similarity_matrix[self.mask_samples_from_same_repr].view(2 * self.batch_size, -1)

        logits = torch.cat((positives, negatives), dim=1)
        logits /= self.temperature

        labels = torch.zeros(2 * self.batch_size).to(self.device).long()
        loss = self.criterion(logits, labels)

        return loss / (2 * self.batch_size)


# class NTXentLoss(nn.Module):
#
#     def __init__(self, device, batch_size, temperature, use_cosine_similarity, queue_size: int = 0,
#                  feat_dim: int | None = None,):
#         super().__init__()
#         self.batch_size = batch_size
#         self.temperature = temperature
#         self.device = device
#         self.queue_size = queue_size
#         self.feat_dim = feat_dim
#
#         self.softmax = nn.Softmax(dim=-1)
#         self.mask_samples_from_same_repr = self._get_correlated_mask()
#         self.similarity_function = self._get_similarity_function(use_cosine_similarity)
#         self.criterion = nn.CrossEntropyLoss(reduction="sum")
#
#         # 如果启用队列，注册 queue 和 指针
#         if self.queue_size > 0:
#             assert self.feat_dim is not None, "feat_dim must be set when using queue."
#             # [Q, D]
#             self.register_buffer("queue", torch.zeros(self.queue_size, self.feat_dim, device=self.device))
#             self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long, device=self.device))
#
#     def _get_similarity_function(self, use_cosine_similarity):
#         if use_cosine_similarity:
#             self._cosine_similarity = nn.CosineSimilarity(dim=-1)
#             return self._cosine_simililarity
#         else:
#             return self._dot_simililarity
#
#     def _get_correlated_mask(self):
#         # 构造 2B×2B 的 mask，去掉 自己 和 正对
#         diag = np.eye(2 * self.batch_size)
#         l1 = np.eye((2 * self.batch_size), 2 * self.batch_size, k=-self.batch_size)
#         l2 = np.eye((2 * self.batch_size), 2 * self.batch_size, k=self.batch_size)
#         mask = torch.from_numpy((diag + l1 + l2))   # 自己 + 正样本位置 = 1
#         mask = (1 - mask).bool()            # 其余位置 = True（可做负样本）
#         return mask.to(self.device)
#
#     @staticmethod
#     def _dot_simililarity(x, y):
#         # x: [N, C], y: [M, C]
#         # 返回 [N, M]
#         v = torch.tensordot(x.unsqueeze(1), y.T.unsqueeze(0), dims=2)
#         return v
#
#     def _cosine_simililarity(self, x, y):
#         # x: [N, C], y: [M, C]
#         # F.cosine_similarity: (N,1,C) vs (1,M,C) -> (N,M)
#         v = self._cosine_similarity(x.unsqueeze(1), y.unsqueeze(0))
#         return v
#
#     @torch.no_grad()
#     def _dequeue_and_enqueue(self, z):
#         """
#         z: [B, D]，入队 zjs（或你想要的那一侧）
#         """
#         if self.queue_size <= 0:
#             return
#
#         z = z.detach()
#         batch_size = z.shape[0]
#         if batch_size > self.queue_size:
#             z = z[: self.queue_size]
#             batch_size = self.queue_size
#
#         ptr = int(self.queue_ptr.item())
#
#         if ptr + batch_size > self.queue_size:
#             first_len = self.queue_size - ptr
#             second_len = batch_size - first_len
#             self.queue[ptr : ptr + first_len, :] = z[:first_len]
#             self.queue[0:second_len, :] = z[first_len:batch_size]
#             ptr = second_len
#         else:
#             self.queue[ptr : ptr + batch_size, :] = z
#             ptr = (ptr + batch_size) % self.queue_size
#
#         self.queue_ptr[0] = ptr
#
#     def forward(self, zis, zjs):
#         """
#         zis, zjs: [B, D]，建议在外部先 F.normalize(z, dim=-1)
#         """
#         B, D = zis.shape
#         assert B == self.batch_size, f"Current batch size {B} != configured {self.batch_size}"
#
#         # 拼成 [2B, D]
#         representations = torch.cat([zjs, zis], dim=0)  # 注意：保持和原代码相同顺序
#         # in-batch 相似度矩阵：[2B, 2B]
#         similarity_matrix = self.similarity_function(representations, representations)
#
#         # 正样本（左右两条对角）
#         l_pos = torch.diag(similarity_matrix, self.batch_size)
#         r_pos = torch.diag(similarity_matrix, -self.batch_size)
#         positives = torch.cat([l_pos, r_pos]).view(2 * self.batch_size, 1)  # [2B,1]
#
#         # in-batch 负样本：[2B, 2B-2]
#         negatives_in_batch = similarity_matrix[self.mask_samples_from_same_repr].view(
#             2 * self.batch_size, -1
#         )
#
#         # 如果不启用队列，就退化成原始 NT-Xent（只用 in-batch negatives）
#         if self.queue_size <= 0:
#             logits = torch.cat((positives, negatives_in_batch), dim=1)
#             logits /= self.temperature
#             labels = torch.zeros(2 * self.batch_size).to(self.device).long()
#             loss = self.criterion(logits, labels)
#             return loss / (2 * self.batch_size)
#
#         # ===== 队列里的负样本 =====
#         with torch.no_grad():
#             queue = self.queue.detach()  # [Q, D]
#
#         # [2B, Q]
#         sim_queue = self.similarity_function(representations, queue)
#
#         # 拼成总的 logits: [2B, 1 + (2B-2) + Q]
#         logits_neg = torch.cat([negatives_in_batch, sim_queue], dim=1)
#         logits = torch.cat((positives, logits_neg), dim=1)
#         logits /= self.temperature
#
#         labels = torch.zeros(2 * self.batch_size).to(self.device).long()
#         loss = self.criterion(logits, labels)
#
#         # 更新负样本队列（用 zjs 当 key）
#         self._dequeue_and_enqueue(zjs)
#
#         return loss / (2 * self.batch_size)