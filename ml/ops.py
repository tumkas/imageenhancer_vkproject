import math
import torch

LUMA_R, LUMA_G, LUMA_B = 0.299, 0.587, 0.114
PARAM_LOG_RANGE = math.log(3.0)
THUMB_SIZE = 224
HIST_LUMA_BINS = 64
HIST_RGB_BINS = 32
N_FEATURES = HIST_LUMA_BINS + 3 * HIST_RGB_BINS + 9

def luma(x: torch.Tensor) -> torch.Tensor:
    return LUMA_R * x[:, 0:1] + LUMA_G * x[:, 1:2] + LUMA_B * x[:, 2:3]

def raw_to_params(t: torch.Tensor) -> torch.Tensor:
    return torch.exp(torch.tanh(t) * PARAM_LOG_RANGE)

def apply_enhancement(x: torch.Tensor, params: torch.Tensor, mu0: torch.Tensor, clamp_output: bool = True) -> torch.Tensor:
    b = params[:, 0].view(-1, 1, 1, 1)
    c = params[:, 1].view(-1, 1, 1, 1)
    s = params[:, 2].view(-1, 1, 1, 1)
    y = x * b
    mu = (mu0.view(-1, 1, 1, 1) * b).clamp(0.0, 1.0)
    y = mu + c * (y - mu)
    yl = luma(y)
    y = yl + s * (y - yl)
    return y.clamp(0.0, 1.0) if clamp_output else y

def compute_features(thumb: torch.Tensor) -> torch.Tensor:
    B = thumb.shape[0]
    npix = thumb.shape[2] * thumb.shape[3]
    y = luma(thumb).reshape(B, -1)

    def hist(v: torch.Tensor, bins: int) -> torch.Tensor:
        idx = (v * bins).long().clamp_(0, bins - 1)
        h = torch.zeros(B, bins, device=v.device, dtype=torch.float32)
        h.scatter_add_(1, idx, torch.ones_like(v, dtype=torch.float32))
        return h / npix

    feats = [hist(y, HIST_LUMA_BINS)]
    for ch in range(3):
        feats.append(hist(thumb[:, ch].reshape(B, -1), HIST_RGB_BINS))
    mean_y = y.mean(dim=1, keepdim=True)
    std_y = y.std(dim=1, unbiased=False, keepdim=True)
    mean_rgb = thumb.mean(dim=(2, 3))
    std_rgb = thumb.reshape(B, 3, -1).std(dim=2, unbiased=False)
    sat = (thumb.max(dim=1).values - thumb.min(dim=1).values).reshape(B, -1)
    mean_sat = sat.mean(dim=1, keepdim=True)
    feats += [mean_y, std_y, mean_rgb, std_rgb, mean_sat]
    return torch.cat(feats, dim=1)

def mean_luma(thumb: torch.Tensor) -> torch.Tensor:
    return luma(thumb).mean(dim=(1, 2, 3))