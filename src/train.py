"""Train both models on GPU: GPU augmentation, AdamW + OneCycle, label smoothing, EMA weights, best-val checkpoint."""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from dataset import SEED, augment, load_splits, to_tensor
from models import MODEL_FILES, build_model, count_params, predict_logits

CONFIG = {"custom": {"epochs": 30, "lr": 3e-3}, "transfer": {"epochs": 12, "lr": 1e-3}}
BATCH, CUSTOM_REPEAT = 256, 5  # custom handwriting oversampled 5x (still <2% of each epoch)


def train(name, splits, device, models_dir):
    torch.manual_seed(SEED)
    cfg = CONFIG[name]
    x_tr = to_tensor(np.concatenate([splits["train"][0]] + [splits["train_custom"][0]] * CUSTOM_REPEAT), device)
    y_tr = torch.as_tensor(np.concatenate([splits["train"][1]] + [splits["train_custom"][1]] * CUSTOM_REPEAT), device=device)
    x_va, y_va = to_tensor(splits["val"][0], device), torch.as_tensor(splits["val"][1], device=device)

    model = build_model(name).to(device)
    if name == "transfer":  # pretrained layers get 10x smaller LR than the new head
        head = list(model.backbone.fc.parameters())
        head_ids = {id(p) for p in head}
        groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": cfg["lr"] / 10},
                  {"params": head, "lr": cfg["lr"]}]
    else:
        groups = [{"params": model.parameters(), "lr": cfg["lr"]}]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    steps = -(-len(x_tr) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], epochs=cfg["epochs"],
                                                steps_per_epoch=steps, pct_start=0.15)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99), use_buffers=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best = {"val_acc": -1.0}
    print(f"\n=== {name}: {count_params(model):,} params, {cfg['epochs']} epochs on {device} ===")
    t0 = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        for idx in torch.randperm(len(x_tr), device=device).split(BATCH):
            xb, yb = augment(x_tr[idx]), y_tr[idx]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(xb)
                loss = criterion(out.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ema.update_parameters(model)
            loss_sum += loss.detach() * len(idx)
            correct += (out.argmax(1) == yb).sum()

        logits = predict_logits(ema.module, x_va)
        val_loss, val_acc = criterion(logits, y_va).item(), (logits.argmax(1) == y_va).float().mean().item()
        for k, v in zip(hist, [loss_sum.item() / len(x_tr), correct.item() / len(x_tr), val_loss, val_acc]):
            hist[k].append(round(v, 5))
        tag = ""
        if val_acc > best["val_acc"] or (val_acc == best["val_acc"] and val_loss < best["val_loss"]):
            best = {"val_acc": val_acc, "val_loss": val_loss, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in ema.module.state_dict().items()}}
            tag = "  *best*"
        print(f"epoch {epoch:02d} | train loss {hist['train_loss'][-1]:.4f} acc {hist['train_acc'][-1]:.2%} | "
              f"val loss {val_loss:.4f} acc {val_acc:.2%}{tag}", flush=True)

    meta = {"params": count_params(model), "epochs": cfg["epochs"], "best_epoch": best["epoch"],
            "best_val_acc": best["val_acc"], "train_time_sec": round(time.perf_counter() - t0, 1)}
    os.makedirs(models_dir, exist_ok=True)
    torch.save({"state_dict": best["state"], "meta": meta}, os.path.join(models_dir, MODEL_FILES[name]))
    print(f"saved {MODEL_FILES[name]} | best val {best['val_acc']:.2%} (epoch {best['epoch']}) | {meta['train_time_sec']} s")
    return {**meta, "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["custom", "transfer", "both"], default="both")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits("data")
    sizes = {k: len(v[1]) for k, v in splits.items()}
    print("splits:", sizes)

    path = "reports/training_history.json"
    os.makedirs("reports", exist_ok=True)
    report = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    report.update({"splits": sizes, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"})
    for name in (["custom", "transfer"] if args.model == "both" else [args.model]):
        report[name] = train(name, splits, device, "models")
    json.dump(report, open(path, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
