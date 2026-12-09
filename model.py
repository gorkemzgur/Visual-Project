"""Öğrenci model tanımı (Proje önerisi Bölüm 2.5).

S0 = MobileNetV3-Large + 3 sınıflı başlık
S2 = S3 = S0 + FFT tabanlı frekans dalı (çıkarım mimarisi aynıdır; damıtma yalnızca eğitimi etkiler)

Mimari olcum.py ile birebir aynıdır (4,21 M / 4,27 M parametre).
Yalnızca PyTorch gerektirir; çalışma zamanında (prototip.py) kullanılmaz.
"""
import torch
import torch.nn as nn
import torchvision.models as models


class FreqBranch(nn.Module):
    """log-genlik spektrumu (1x224x224) -> 64 boyutlu gömme."""

    def __init__(self):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1, bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.net = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), blk(64, 64),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class FaceAttackNet(nn.Module):
    """Sınıflar: 0 = gerçek, 1 = fiziksel saldırı, 2 = dijital saldırı."""

    def __init__(self, use_freq=True, pretrained=False):
        super().__init__()
        self.use_freq = use_freq
        w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.mobilenet_v3_large(weights=w)
        self.backbone.classifier = self.backbone.classifier[:-1]  # 1280 boyutlu gömme
        self.freq = FreqBranch() if use_freq else None
        self.head = nn.Linear(1280 + (64 if use_freq else 0), 3)

    def forward(self, img, spec=None):
        f = self.backbone(img)
        if self.use_freq:
            f = torch.cat([f, self.freq(spec)], dim=1)
        return self.head(f)
