import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# -----------------------------
# Soft histogram over pixels
# -----------------------------
class SoftHistogram(nn.Module):
    def __init__(self, bins: int = 32, min: float = 0.0, max: float = 1.0, sigma: float = 0.01):
        super().__init__()
        self.bins = bins
        self.min = min
        self.max = max
        self.sigma = sigma
        self.delta = (max - min) / bins
        centers = min + self.delta * (0.5 + torch.arange(bins))
        self.register_buffer("centers", centers)  # [bins]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, NP, P]  (NP个patch，每patch有P个像素)
        return: [B, C, NP, bins]
        """
        # -> [B, C, NP, P, 1]
        x = x.unsqueeze(-1)
        centers = self.centers.to(x.device)  # [bins]
        # -> [B, C, NP, P, bins]
        w = torch.exp(-0.5 * ((x - centers) / (self.sigma + 1e-12)) ** 2)
        # 按像素聚合：对P维做平均，得到每个patch的直方图统计
        hist = w.mean(dim=-2)  # [B, C, NP, bins]
        return hist


# -----------------------------
# Grid-aware distribution stem
# -----------------------------
class GridDistributionStem(nn.Module):
    def __init__(self, out_dim: int = 128, bins: int = 32, sigma: float = 0.05, grid_size: int = -1):
        """
        grid_size: 将 HxW 均匀切分为 (grid_size x grid_size) 个非重叠patch。
                   若为 -1，则按输入尺寸自动选择：
                       min(H,W) >= 64 -> 8
                       min(H,W) >= 32 -> 4
                       else           -> 2
        """
        super().__init__()
        self.grid_size = grid_size
        self.hist_layer = SoftHistogram(bins=bins, sigma=sigma)
        self.bins = bins
        self._proj = None  # 延迟创建（因为 in_dim 依赖于实际 NP）
        self.out_dim = out_dim

    def _auto_grid(self, H: int, W: int) -> int:
        m = min(H, W)
        return 8

    def _ensure_proj(self, in_dim: int, device: torch.device):
        """确保投影层在正确的设备上并且只创建一次。"""
        if self._proj is None:
            self._proj = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, 256),
                nn.GELU(),
                nn.Linear(256, self.out_dim)
            ).to(device)

    def _extract_grid(self, x: torch.Tensor, g: int) -> torch.Tensor:
        """
        x: [B,3,H,W]，像素值在 [0,1]
        return: x_grid [B,3,NP,P]  (NP=g*g, P=patch_area)
        """
        B, C, H, W = x.shape
        # 若尺寸不整除，插值到最接近能整除的尺寸（对统计影响有限）
        if (H % g != 0) or (W % g != 0):
            new_h = (H // g + (1 if H % g != 0 else 0)) * g
            new_w = (W // g + (1 if W % g != 0 else 0)) * g
            x = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)
            B, C, H, W = x.shape

        ph, pw = H // g, W // g
        # unfold -> [B, C*ph*pw, NP]
        patches = F.unfold(x, kernel_size=(ph, pw), stride=(ph, pw))
        NP = patches.shape[-1]
        P = ph * pw
        # -> [B, C, NP, P]
        x_grid = patches.view(B, C, P, NP).permute(0, 1, 3, 2).contiguous()
        return x_grid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B,3,H,W] in [0,1]
        return: dist_feat [B, out_dim]
        """
        B, C, H, W = x.shape
        g = self.grid_size if self.grid_size != -1 else self._auto_grid(H, W)
        assert g >= 2, "grid_size must be >= 2"

        # 划网格并计算每个patch的统计
        x_grid = self._extract_grid(x, g)        # [B,3,NP,P]
        B, C, NP, P = x_grid.shape

        hist = self.hist_layer(x_grid)           # [B,3,NP,bins]
        mean = x_grid.mean(-1)                   # [B,3,NP]
        std  = x_grid.std(-1) + 1e-6             # [B,3,NP]
        z = (x_grid - mean[..., None]) / std[..., None]
        skew = (z ** 3).mean(-1)                 # [B,3,NP]
        kurt = (z ** 4).mean(-1) - 3.0           # [B,3,NP]

        # 聚合：每个patch得到 (bins+4) 个统计量
        grid_feat = torch.cat([
            hist,                     # [B,3,NP,bins]
            mean[..., None],          # [B,3,NP,1]
            std[..., None],           # [B,3,NP,1]
            skew[..., None],          # [B,3,NP,1]
            kurt[..., None],          # [B,3,NP,1]
        ], dim=3).contiguous()        # [B,3,NP,(bins+4)]

        # 展平后 -> [B, NP*3*(bins+4)]
        grid_feat = grid_feat.view(B, -1)
        in_dim = NP * 3 * (self.bins + 4)

        # 创建并放到正确设备
        self._ensure_proj(in_dim, x.device)
        # 投影到固定维度（如 128）
        return self._proj(grid_feat)             # [B, out_dim]


# -----------------------------
# ResNet18 + grid distribution stem
# -----------------------------
class ResNet18Dist(nn.Module):
    def __init__(self, pretrained: bool = True, bins: int = 32, dist_dim: int = 128, grid_size: int = -1):
        super().__init__()
        # ResNet 主干
        self.backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )
        self.backbone.fc = nn.Identity()
        self.feat_dim = 512

        # 分布特征分支（网格）
        self.dist_stem = GridDistributionStem(out_dim=dist_dim, bins=bins, sigma=0.05, grid_size=grid_size)
        self.dist_dim = dist_dim

        # 融合后的分类头
        self.head = nn.Sequential(
            nn.LayerNorm(self.feat_dim + self.dist_dim),
            nn.Linear(self.feat_dim + self.dist_dim, 256),
            nn.GELU(),
            nn.Linear(256, 1)
        )

        # ImageNet 归一化常数
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor):
        """
        返回:
          logits: [B]  （注意这里 squeeze 到一维，兼容 BCEWithLogitsLoss 的 [B] 标签）
          dist_feat: [B, dist_dim]
        """
        # 分布分支用原始 [0,1] 像素
        dist_feat = self.dist_stem(x)  # [B, dist_dim]

        # CNN 分支用 ImageNet 标准化
        x_norm = (x - self.im_mean.to(x.device)) / self.im_std.to(x.device)
        cnn_feat = self.backbone(x_norm)  # [B, 512]

        # 融合 & 分类
        feat = torch.cat([cnn_feat, dist_feat], dim=1)      # [B, 512+dist_dim]
        logits = self.head(feat).squeeze(-1)                # [B]  <-- 关键修正
        return logits, dist_feat
