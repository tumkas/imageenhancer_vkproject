import torch
import torch.nn as nn
from ops import N_FEATURES

def conv_bn(cin, cout, k, s):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )

def dw_block(cin, cout, s):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, s, padding=1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )

class GlobalAvgMax(nn.Module):
    def forward(self, x):
        return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)

class HistMLP(nn.Module):
    name = "hist_mlp"

    def __init__(self, hidden=(192, 96)):
        super().__init__()
        dims = [N_FEATURES, *hidden]
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU(inplace=True)]
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(dims[-1], 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, thumb, feats):
        return self.head(self.mlp(feats))

class ParamNet(nn.Module):
    def __init__(self, widths, hist_hidden, head_hidden, name):
        super().__init__()
        self.name = name
        w = widths
        blocks = [conv_bn(3, w[0], 3, 2)]
        strides = [2, 1, 2, 1, 2, 2]
        for i, s in enumerate(strides):
            blocks.append(dw_block(w[i], w[i + 1], s))
        self.cnn = nn.Sequential(*blocks)
        self.pool = GlobalAvgMax()
        self.hist = nn.Sequential(
            nn.Linear(N_FEATURES, hist_hidden), nn.ReLU(inplace=True)
        )
        self.fuse = nn.Sequential(
            nn.Linear(2 * w[-1] + hist_hidden, head_hidden), nn.ReLU(inplace=True)
        )
        self.head = nn.Linear(head_hidden, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, thumb, feats):
        z = self.pool(self.cnn(thumb))
        h = self.hist(feats)
        return self.head(self.fuse(torch.cat([z, h], dim=1)))

def build_model(arch: str) -> nn.Module:
    if arch == "a":
        return HistMLP()
    if arch == "b":
        return ParamNet([16, 32, 48, 64, 96, 96, 128], 96, 160, "cnn_s")
    if arch == "c":
        return ParamNet([24, 48, 72, 96, 144, 144, 192], 128, 224, "cnn_m")
    raise ValueError(f"unknown arch {arch!r}")

def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())