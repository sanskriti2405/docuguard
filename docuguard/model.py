"""
ForensicUNet - deep-learning part of DocuGuard.

Input : 7 forensic channels at FULL resolution (no resizing - resizing would erase the very traces we need)
Output: 1 channel "tampering probability" per pixel (a heatmap).
Small on purpose (about 0.8 M parameters): it learns texture statistics, not objects, so it does not need
a big ImageNet backbone, trains on a CPU, and runs on a laptop / phone via ONNX.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(i, o, k=3, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, padding=d * (k // 2), dilation=d, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.a, self.b = conv_bn(i, o), conv_bn(o, o)
        self.skip = nn.Conv2d(i, o, 1, bias=False) if i != o else nn.Identity()

    def forward(self, x):
        return self.b(self.a(x)) + self.skip(x)


class ForensicUNet(nn.Module):
    def __init__(self, in_ch=7, ch=(16, 32, 64, 128)):
        super().__init__()
        c1, c2, c3, c4 = ch
        self.stem = conv_bn(in_ch, c1, 3)                    # full resolution: reads the noise texture
        self.down1 = conv_bn(c1, c2, 3, s=2)                 # 1/2
        self.e2 = Block(c2, c2)
        self.e3 = Block(c2, c3)                              # 1/4
        self.e4 = Block(c3, c4)                              # 1/8
        self.ctx = nn.Sequential(conv_bn(c4, c4, 3, d=2), conv_bn(c4, c4, 3, d=4))   # compare with wide surroundings
        self.d3 = Block(c4 + c3, c3)
        self.d2 = Block(c3 + c2, c2)
        self.d1 = conv_bn(c2 + c1, c1)
        self.head = nn.Conv2d(c1, 1, 1)

    def forward(self, x):
        s1 = self.stem(x)
        s2 = self.e2(self.down1(s1))
        s3 = self.e3(F.max_pool2d(s2, 2))
        s4 = self.ctx(self.e4(F.max_pool2d(s3, 2)))
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        y = self.d3(up(s4, s3))
        y = self.d2(up(y, s2))
        y = self.d1(up(y, s1))
        return self.head(y)
