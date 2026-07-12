import argparse
import json
import struct
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from model import build_model
from ops import (
    HIST_LUMA_BINS, HIST_RGB_BINS, LUMA_B, LUMA_G, LUMA_R, N_FEATURES,
    PARAM_LOG_RANGE, THUMB_SIZE, apply_enhancement, compute_features,
    mean_luma, raw_to_params,
)

PROJECT = Path(__file__).resolve().parents[2]

def fold_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    w = conv.weight.detach().double().numpy()
    gamma = bn.weight.detach().double().numpy()
    beta = bn.bias.detach().double().numpy()
    mean = bn.running_mean.detach().double().numpy()
    var = bn.running_var.detach().double().numpy()
    scale = gamma / np.sqrt(var + bn.eps)
    w_f = w * scale.reshape(-1, 1, 1, 1)
    b_f = beta - mean * scale
    return w_f, b_f

class BinWriter:
    def __init__(self):
        self.chunks = []
        self.offset = 0

    def add(self, arr: np.ndarray) -> int:
        off = self.offset
        a = arr.astype(np.float16).ravel()
        self.chunks.append(a)
        self.offset += a.size
        return off

    def save(self, path: Path):
        with open(path, "wb") as f:
            for c in self.chunks:
                f.write(c.tobytes())

def export_conv(w, layers, bw, kind, stride):
    weight, bias = w
    if kind == "conv":
        cout, cin, k, _ = weight.shape
        hwio = weight.transpose(2, 3, 1, 0)
        layers.append({
            "op": "conv", "cin": cin, "cout": cout, "k": k, "s": stride,
            "w": bw.add(hwio), "b": bw.add(bias),
        })
    elif kind == "dw":
        c, _, k, _ = weight.shape
        hwc = weight[:, 0].transpose(1, 2, 0)
        layers.append({
            "op": "dw", "c": c, "k": k, "s": stride,
            "w": bw.add(hwc), "b": bw.add(bias),
        })
    elif kind == "pw":
        cout, cin, _, _ = weight.shape
        io = weight[:, :, 0, 0].transpose(1, 0)
        layers.append({
            "op": "pw", "cin": cin, "cout": cout,
            "w": bw.add(io), "b": bw.add(bias),
        })

def export_dense(lin: nn.Linear, bw, act="relu"):
    w = lin.weight.detach().double().numpy().transpose(1, 0)
    b = lin.bias.detach().double().numpy() if lin.bias is not None else np.zeros(lin.out_features)
    return {"op": "dense", "cin": lin.in_features, "cout": lin.out_features, "w": bw.add(w), "b": bw.add(b), "act": act}

def build_folded_manifest(model, arch):
    bw = BinWriter()
    cnn_layers = []
    if arch in ("b", "c"):
        blocks = list(model.cnn.children())
        stem = list(blocks[0].children())
        export_conv(fold_bn(stem[0], stem[1]), cnn_layers, bw, "conv", stem[0].stride[0])
        for blk in blocks[1:]:
            ch = list(blk.children())
            export_conv(fold_bn(ch[0], ch[1]), cnn_layers, bw, "dw", ch[0].stride[0])
            export_conv(fold_bn(ch[3], ch[4]), cnn_layers, bw, "pw", 1)
        hist_mlp = [export_dense(model.hist[0], bw)]
        fuse = [export_dense(model.fuse[0], bw)]
        head = [export_dense(model.head, bw, act="none")]
    else:
        hist_mlp = []
        seq = [m for m in model.mlp.children() if isinstance(m, nn.Linear)]
        fuse = [export_dense(m, bw) for m in seq]
        head = [export_dense(model.head, bw, act="none")]

    manifest = {
        "format": "imagehighlighter-v1",
        "arch": arch,
        "thumb": THUMB_SIZE,
        "paramLogRange": PARAM_LOG_RANGE,
        "luma": [LUMA_R, LUMA_G, LUMA_B],
        "hist": {"lumaBins": HIST_LUMA_BINS, "rgbBins": HIST_RGB_BINS, "nFeatures": N_FEATURES},
        "dtype": "f16",
        "cnn": cnn_layers,
        "histMlp": hist_mlp,
        "fuse": fuse,
        "head": head,
        "totalFloats": bw.offset,
    }
    return manifest, bw

class FoldedRunner(nn.Module):
    def __init__(self, manifest, bin_path):
        super().__init__()
        raw = np.fromfile(bin_path, dtype=np.float16).astype(np.float32)
        self.w = raw
        self.m = manifest

    def _get(self, off, n):
        return torch.from_numpy(self.w[off:off + n].copy())

    def forward(self, thumb, feats):
        m = self.m
        x = thumb
        for L in m["cnn"]:
            if L["op"] == "conv":
                w = self._get(L["w"], L["k"] ** 2 * L["cin"] * L["cout"]).reshape(L["k"], L["k"], L["cin"], L["cout"]).permute(3, 2, 0, 1)
                b = self._get(L["b"], L["cout"])
                x = torch.relu(nn.functional.conv2d(x, w, b, L["s"], L["k"] // 2))
            elif L["op"] == "dw":
                w = self._get(L["w"], L["k"] ** 2 * L["c"]).reshape(L["k"], L["k"], L["c"]).permute(2, 0, 1).unsqueeze(1)
                b = self._get(L["b"], L["c"])
                x = torch.relu(nn.functional.conv2d(x, w, b, L["s"], L["k"] // 2, groups=L["c"]))
            else:
                w = self._get(L["w"], L["cin"] * L["cout"]).reshape(L["cin"], L["cout"]).T.unsqueeze(-1).unsqueeze(-1)
                b = self._get(L["b"], L["cout"])
                x = torch.relu(nn.functional.conv2d(x, w, b))

        def run_dense(v, spec):
            for L in spec:
                w = self._get(L["w"], L["cin"] * L["cout"]).reshape(L["cin"], L["cout"])
                b = self._get(L["b"], L["cout"])
                v = v @ w + b
                if L.get("act", "relu") == "relu":
                    v = torch.relu(v)
            return v

        h = run_dense(feats, m["histMlp"]) if m["histMlp"] else feats
        if m["cnn"]:
            z = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
            v = torch.cat([z, h], dim=1)
        else:
            v = h
        v = run_dense(v, m["fuse"])
        return run_dense(v, m["head"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=str(PROJECT / "ml/exported"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    model = build_model(arch)
    model.load_state_dict(ckpt["state"])
    model.eval()

    manifest, bw = build_folded_manifest(model, arch)
    bw.save(out / "model.bin")
    manifest["metrics"] = ckpt.get("metrics", {})
    with open(out / "model.json", "w") as f:
        json.dump(manifest, f)
    size = (out / "model.bin").stat().st_size
    print(f"exported arch={arch} floats={manifest['totalFloats']:,} bin={size/1024:.0f}KB")

    torch.manual_seed(123)
    runner = FoldedRunner(manifest, out / "model.bin")
    n_fix = 6
    thumbs = torch.rand(n_fix, 3, THUMB_SIZE, THUMB_SIZE)
    thumbs = 0.7 * nn.functional.avg_pool2d(thumbs, 9, 1, 4) + 0.3 * torch.rand_like(thumbs)
    feats = compute_features(thumbs)
    with torch.no_grad():
        t_orig = model(thumbs, feats)
        t_fold = runner(thumbs, feats)
    fold_err = (t_orig - t_fold).abs().max().item()
    print(f"fold+fp16 raw-output max err: {fold_err:.5f}")
    assert fold_err < 0.02

    params = raw_to_params(t_fold)
    img = torch.rand(n_fix, 3, 24, 16)
    mu0 = mean_luma(thumbs)
    applied = apply_enhancement(img, params, mu0)

    fx_bin = b""
    def add(arr):
        nonlocal fx_bin
        a = np.ascontiguousarray(arr.detach().numpy().astype(np.float32))
        off = len(fx_bin) // 4
        fx_bin += a.tobytes()
        return {"off": off, "shape": list(a.shape)}

    fx = {
        "thumbs": add(thumbs), "feats": add(feats), "rawOut": add(t_fold),
        "params": add(params), "mu0": add(mu0), "applyInput": add(img),
        "applyOutput": add(applied),
    }
    (out / "fixtures.bin").write_bytes(fx_bin)
    with open(out / "fixtures.json", "w") as f:
        json.dump(fx, f)
    print(f"fixtures: {len(fx_bin)/1024:.0f}KB, params sample: {params[0].tolist()}")

if __name__ == "__main__":
    main()