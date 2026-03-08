# 旧版本代码已备份，新版flash-attn内部集成了这些功能，因此引用flash-attn的包来实现这些功能
"""
RMSNorm 实现层 (适配版本)。
将 lit-gpt 的接口适配到 flash-attn 2.8.3 的实现。
"""

"""
RMSNorm 实现层 (适配版本)。
将 lit-gpt 的接口适配到 flash-attn 2.8.3 的实现。
"""

import torch
import torch.nn as nn
from flash_attn.ops.triton.layer_norm import RMSNorm as FlashRMSNorm

class RMSNorm(nn.Module):
    """与 lit-gpt 原版接口兼容的 RMSNorm"""
    def __init__(self, size: int, dim: int = -1, eps: float = 1e-5):
        super().__init__()
        # dim 参数检查
        if dim != -1:
            raise ValueError(f"FlashRMSNorm 仅支持在最后一维归一化(dim=-1)，但 dim={dim}")
        
        # 创建 flash-attn 的 RMSNorm
        self._norm = FlashRMSNorm(hidden_size=size, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x)

    @property
    def weight(self) -> torch.Tensor:
        """提供 weight 属性访问"""
        return self._norm.weight

# FusedRMSNorm 与 RMSNorm 相同（都是融合版本）
FusedRMSNorm = RMSNorm