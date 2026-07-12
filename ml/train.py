import argparse
import json
import math
import os
import time
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from dataset import EnhanceDataset
from model import build_model, count_params
from ops import apply_enhancement, compute_features, raw_to_params

PROJECT = Path(__file__).resolve().parents[2]

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def psnr_per_sample(a, b):
    mse = F.mse_loss(a, b, reduction="none").mean(dim=(1, 2, 3)).clamp(min=1e-10)
    return -10.0 * torch.log10(mse)

def evaluate(model, loader, device):
    model.eval()
    gains = []
    with torch.no_grad():
        for batch in loader:
            thumb = batch["thumb"].to(device, non_blocking=True)
            x_deg = batch["x_deg"].to(device, non_blocking=True)
            x_clean = batch["x_clean"].to(device, non_blocking=True)
            mu0 = batch["mu0"].to(device, non_blocking=True)
            
            feats = compute_features(thumb)
            params = raw_to_params(model(thumb, feats))
            fixed = apply_enhancement(x_deg, params, mu0)
            
            p_deg = psnr_per_sample(x_deg, x_clean)
            p_fix = psnr_per_sample(fixed, x_clean)
            gains.append((p_fix - p_deg).cpu())
            
    model.train()
    if not gains:
        return {"score": 0.0, "gain_deg": 0.0}
        
    g = torch.cat(gains)
    out = {
        "gain_deg": g.mean().item(),
        "gain_median": g.median().item(),
        "gain_p10": g.quantile(0.10).item(),
        "worse_frac": (g < -0.5).float().mean().item(),
    }
    out["score"] = out["gain_deg"]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["a", "b", "c"])
    ap.add_argument("--data", default=str(PROJECT / "ml/data"))
    ap.add_argument("--out", default=str(PROJECT / "ml/runs"))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ddp", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--loss", choices=["abs", "rel"], default="abs")
    ap.add_argument("--relfloor", type=float, default=0.01)
    ap.add_argument("--relcap", type=float, default=25.0)
    ap.add_argument("--prior", type=float, default=0.02)
    ap.add_argument("--chroma", type=float, default=0.0)
    ap.add_argument("--init_from", default="")
    args = ap.parse_args()

    rank, world = 0, 1
    if args.ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.manual_seed(42 + rank)
    is_main = rank == 0

    run_name = f"{args.arch}{('_' + args.tag) if args.tag else ''}"
    out_dir = Path(args.out) / run_name
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = EnhanceDataset(f"{args.data}/low", f"{args.data}/high", train=True)
    val_ds = EnhanceDataset(f"{args.data}/low", f"{args.data}/high", train=False)
    
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True) if args.ddp else None
    train_dl = DataLoader(
        train_ds, batch_size=args.bs, shuffle=sampler is None, sampler=sampler,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        persistent_workers=True, prefetch_factor=4,
    )
    val_dl = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=6, pin_memory=True)

    model = build_model(args.arch).to(device)
    if args.init_from:
        ckpt0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt0["state"])
        if is_main:
            print(f"[{run_name}] init from {args.init_from}", flush=True)
    if is_main:
        print(f"[{run_name}] params={count_params(model):,} world={world}", flush=True)
    if args.ddp:
        model = DDP(model, device_ids=[device.index])
    raw_model = model.module if args.ddp else model

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * step / args.warmup
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * p))

    best_score, step, t0 = -1e9, 0, time.time()
    log_path = out_dir / "log.jsonl"
    it = iter(train_dl)
    epoch = 0
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            epoch += 1
            if sampler is not None:
                sampler.set_epoch(epoch)
            it = iter(train_dl)
            batch = next(it)
        step += 1
        for g in opt.param_groups:
            g["lr"] = lr_at(step)

        thumb = batch["thumb"].to(device, non_blocking=True)
        x_deg = batch["x_deg"].to(device, non_blocking=True)
        x_clean = batch["x_clean"].to(device, non_blocking=True)
        mu0 = batch["mu0"].to(device, non_blocking=True)
        is_clean = batch["is_clean"].to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = compute_features(thumb)
            t = model(thumb, feats)
            params = raw_to_params(t.float())
            y_raw = apply_enhancement(x_deg.float(), params, mu0, clamp_output=False)
            y = y_raw.clamp(0.0, 1.0)
            l1_i = (y - x_clean).abs().mean(dim=(1, 2, 3))
            
            if args.chroma > 0:
                def _chroma(v):
                    yl = (0.299 * v[:, 0:1] + 0.587 * v[:, 1:2] + 0.114 * v[:, 2:3])
                    return v - yl
                l1_i = l1_i + args.chroma * ((_chroma(y) - _chroma(x_clean)).abs().mean(dim=(1, 2, 3)))
            
            if args.loss == "rel":
                with torch.no_grad():
                    l1_id = (x_deg - x_clean).abs().mean(dim=(1, 2, 3))
                    w_i = (1.0 / (l1_id + args.relfloor)).clamp(0.5, args.relcap)
                l_rec = (w_i * l1_i).sum() / w_i.sum()
            else:
                l_rec = l1_i.mean()
            
            l_range = (F.relu(y_raw - 1.0) ** 2 + F.relu(-y_raw) ** 2).mean()
            l_prior = (t.float().abs().mean(dim=1) * is_clean).mean()
            loss = l_rec + 0.05 * l_range + args.prior * l_prior

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        if is_main and step % 100 == 0:
            print(f"[{run_name}] step {step}/{args.steps} loss={loss.item():.4f} l1={l_rec.item():.4f} {(time.time()-t0):.0f}s", flush=True)
        
        if step % args.eval_every == 0 or step == args.steps:
            if args.ddp:
                dist.barrier()
            if is_main:
                m = evaluate(raw_model, val_dl, device)
                m.update({"step": step, "loss": loss.item(), "wall_s": time.time() - t0})
                with open(log_path, "a") as f:
                    f.write(json.dumps(m) + "\n")
                print(f"[{run_name}] EVAL {json.dumps(m)}", flush=True)
                if m["score"] > best_score:
                    best_score = m["score"]
                    torch.save({"arch": args.arch, "state": raw_model.state_dict(), "metrics": m}, out_dir / "best.pt")
            if args.ddp:
                dist.barrier()

    if is_main:
        print(f"[{run_name}] DONE best_score={best_score:.3f}", flush=True)
    if args.ddp:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()