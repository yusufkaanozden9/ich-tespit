"""Stage 1 (2.5D slice CNN) and stage 2 (bidirectional GRU over a series)."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

from .config import LABELS

# ImageNet stats, repeated over windows / slices.
_MEAN, _STD = 0.45, 0.25


class SliceModel(nn.Module):
    def __init__(self, backbone: str = "tf_efficientnetv2_s.in21k_ft_in1k", in_chans: int = 9,
                 num_classes: int = len(LABELS), pretrained: bool = True, drop: float = 0.3,
                 drop_path: float = 0.0):
        super().__init__()
        kw = {"drop_path_rate": drop_path} if drop_path else {}   # no parameters: checkpoints stay compatible
        self.backbone = timm.create_model(backbone, pretrained=pretrained, in_chans=in_chans,
                                          num_classes=0, global_pool="avg", **kw)
        self.feat_dim = self.backbone.num_features
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(self.feat_dim, num_classes)

    @staticmethod
    def normalize(x_uint8: torch.Tensor) -> torch.Tensor:
        return (x_uint8.float() / 255.0 - _MEAN) / _STD

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        f = self.features(x)
        logits = self.head(self.drop(f))
        return (logits, f) if return_features else logits


class SeqModel(nn.Module):
    """Refines per-slice predictions using the whole series.

    Output logits = stage-1 logits + learned correction, so it starts close to
    stage 1 and only has to learn what context adds.
    """

    def __init__(self, in_dim: int, hidden: int = 256, num_layers: int = 2,
                 num_classes: int = len(LABELS), drop: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim + num_classes, hidden), nn.LayerNorm(hidden),
                                  nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(hidden, hidden, num_layers=num_layers, batch_first=True,
                          bidirectional=True, dropout=drop if num_layers > 1 else 0.0)
        self.out = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * hidden, num_classes))
        nn.init.zeros_(self.out[1].weight); nn.init.zeros_(self.out[1].bias)

    def forward(self, feats: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.proj(torch.cat([feats, logits], -1))
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
        return logits + self.out(out)


def weighted_bce(logits: torch.Tensor, y: torch.Tensor, weights: torch.Tensor,
                 mask: torch.Tensor | None = None) -> torch.Tensor:
    """BCE weighted per class the same way as the competition metric."""
    l = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    l = (l * weights).sum(-1) / weights.sum()
    if mask is not None:
        return (l * mask).sum() / mask.sum().clamp(min=1)
    return l.mean()


def weighted_asl(logits: torch.Tensor, y: torch.Tensor, weights: torch.Tensor,
                 gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05) -> torch.Tensor:
    """Asymmetric Loss (Ridnik et al., 2021), class-weighted like weighted_bce.

    Down-weights easy negatives (focusing gamma_neg) and ignores negatives with p < clip,
    so rare positives get more of the gradient. Outputs are no longer calibrated
    probabilities: stage 2 + the calibration step are expected to fix that.
    """
    p = torch.sigmoid(logits)
    p_neg = (p - clip).clamp(min=0) if clip > 0 else p
    lp = -y * (1 - p).pow(gamma_pos) * nn.functional.logsigmoid(logits)
    ln = -(1 - y) * p_neg.pow(gamma_neg) * torch.log((1 - p_neg).clamp(min=1e-8))
    l = ((lp + ln) * weights).sum(-1) / weights.sum()
    return l.mean()
