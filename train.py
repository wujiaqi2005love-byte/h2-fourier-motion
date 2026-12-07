"""Reproducible offline training, model selection and held-out evaluation."""
import argparse
import copy
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from data import HISTORY, HORIZON, JOINTS, STRIDE, make_splits, read_h2, synthetic
from models import MotionModel, dct_basis

SPECS = {"Time": ("Time", 8), "DCT-K4": ("DCT", 4), "DCT-K8": ("DCT", 8),
         "DCT-K16": ("DCT", 16), "ATFML": ("ATFML", 8), "Fixed fusion": ("Fixed fusion", 8)}
DEGREES = 180 / np.pi


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_one(model, train, val, scale, args, seed, label):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.0002)
    sampler = torch.Generator().manual_seed(seed)
    best, weights, history = float("inf"), None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for index in torch.randperm(len(train), generator=sampler).split(args.batch):
            chunk = train[index]
            prediction = model(chunk[:, :HISTORY])
            loss = nn.functional.mse_loss(prediction, chunk[:, HISTORY:])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss for {label}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(chunk)
        scheduler.step()
        model.eval()
        with torch.inference_mode():
            residual = torch.cat([model(x[:, :HISTORY]) - x[:, HISTORY:] for x in val.split(args.batch)])
            val_rmse = ((residual * scale * DEGREES).square().mean().sqrt()).item()
        if val_rmse < best:
            best, weights = val_rmse, copy.deepcopy(model.state_dict())
            best_epoch = epoch
        history.append({"seed": seed, "model": label, "epoch": epoch,
                        "train_mse_normalized": total / len(train), "val_rmse_deg": val_rmse})
        if epoch == 1 or epoch % 4 == 0 or epoch == args.epochs:
            print(f"{seed} {label:12s} epoch {epoch:02d} val {val_rmse:.3f} deg", flush=True)
    model.load_state_dict(weights)
    return history, best_epoch


@torch.inference_mode()
def evaluate(model, raw, mean, scale, batch):
    prediction, gates, bands = [], [], []
    for x in ((raw[:, :HISTORY] - mean) / scale).split(batch):
        y, gate, band = model(x, diagnostics=True)
        prediction.append(y * scale + mean)
        if band is not None:
            gates.append(gate)
            bands.append(band)
    probe = (raw[:1, :HISTORY] - mean) / scale
    for _ in range(15):
        model(probe)
    times = []
    for _ in range(100):
        start = perf_counter()
        model(probe)
        times.append((perf_counter() - start) * 1e3)
    return torch.cat(prediction), np.median(times), gates, bands


def metric_row(seed, label, pred, raw, hz, parameter_count, latency, epoch):
    truth = raw[:, HISTORY:]
    difference = (pred - truth) * DEGREES
    prior = raw[:, HISTORY - 1:HISTORY]
    velocity_error = torch.diff(torch.cat((prior, pred), 1), dim=1)
    velocity_error -= torch.diff(torch.cat((prior, truth), 1), dim=1)
    return {"seed": seed, "model": label, "best_epoch": epoch,
            "rmse_deg": difference.square().mean().sqrt().item(),
            "mae_deg": difference.abs().mean().item(),
            "last_rmse_deg": difference[:, -1].square().mean().sqrt().item(),
            "vel_rmse_deg_s": (velocity_error * (hz * DEGREES)).square().mean().sqrt().item(),
            "parameters": parameter_count, "median_ms_batch1": float(latency)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data_source = parser.add_mutually_exclusive_group(required=True)
    data_source.add_argument("--zip", type=Path, help="local H2 LeRobot ZIP archive")
    data_source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[21, 37])
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.threads) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs, batch and threads, and unique training seeds")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    source = args.zip
    episodes, hz = synthetic() if args.synthetic else read_h2(source)
    splits, ids = make_splits(episodes)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "checkpoints").mkdir()
    meta = {"source": "synthetic" if args.synthetic else str(source.resolve()),
            "episodes_read": len(episodes), "frames_read": sum(len(e[1]) for e in episodes),
            "fps": hz, "history": HISTORY, "horizon": HORIZON, "stride": STRIDE,
            "joints": JOINTS, "ids": ids, "split_seed": 42, "seeds": args.seeds,
            "window_counts": {key: len(v[0]) for key, v in splits.items()},
            "epochs": args.epochs, "batch": args.batch, "threads": args.threads,
            "python": platform.python_version(), "torch": str(torch.__version__)}
    (args.out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    raw_train, raw_val, raw = (torch.from_numpy(splits[key][0]) for key in ("train", "val", "test"))
    # Estimate scaling once, from training history only.
    histories = raw_train[:, :HISTORY]
    mean = histories.mean(dim=(0, 1))
    scale = histories.std(dim=(0, 1)).clamp_min(1e-5)
    train, val = (raw_train - mean) / scale, (raw_val - mean) / scale
    truth = raw[:, HISTORY:]
    anchor = raw[:, HISTORY - 1:HISTORY]
    recent_velocity = (anchor - raw[:, HISTORY - 5:HISTORY - 4]) / 4
    forecasts = {"Hold": anchor.expand_as(truth),
                 "Linear": anchor + recent_velocity * torch.arange(1, HORIZON + 1)[None, :, None]}
    rows = [metric_row("analytic", name, prediction, raw, hz, 0, float("nan"), 0)
            for name, prediction in forecasts.items()]
    curves, arrays = [], {"raw": raw.numpy(), "index": splits["test"][1], "phase": splits["test"][2]}
    arrays.update({f"analytic::{name}": pred.numpy() for name, pred in forecasts.items()})
    for seed in args.seeds:
        for label, (kind, k) in SPECS.items():
            torch.manual_seed(seed)
            model = MotionModel(kind, k)
            history, epoch = train_one(model, train, val, scale, args, seed, label)
            pred, latency, gate, band = evaluate(model, raw, mean, scale, args.batch)
            parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if label == "Fixed fusion":
                parameters = sum(p.numel() for n, p in model.named_parameters()
                                 if not n.startswith(("frequency_score.", "frequency_query.", "gate.")))
            row = metric_row(seed, label, pred, raw, hz, parameters, latency, epoch)
            print(f"Completed {seed} {label}: {row['rmse_deg']:.3f} deg test RMSE", flush=True)
            curves.extend(history)
            rows.append(row)
            arrays[f"{seed}::{label}"] = pred.numpy()
            if band:
                arrays[f"{seed}::gate"] = torch.cat(gate).numpy()
                arrays[f"{seed}::band"] = torch.cat(band).numpy()
            torch.save({"kind": kind, "k": k, "weights": model.state_dict(),
                        "mean": mean, "scale": scale, "history": HISTORY,
                        "horizon": HORIZON, "joints": JOINTS},
                       args.out / "checkpoints" / f"{seed}_{label.replace(' ', '_')}.pt")
            write_csv(args.out / "metrics.csv", rows)
            write_csv(args.out / "learning.csv", curves)

    # Oracle reconstruction of the true FUTURE is separate from forecasting.
    reconstruction = []
    for k in [1, 2, 4, 8, 12, 16, HORIZON]:
        basis = dct_basis(HORIZON, k)
        delta = truth - anchor
        coefficients = basis @ delta
        error_deg = ((basis.T @ coefficients) - delta) * DEGREES
        energy = coefficients.square().sum() / delta.square().sum().clamp_min(1e-12)
        reconstruction.append({"k": k, "rmse_deg": error_deg.square().mean().sqrt().item(),
                               "energy_fraction": energy.item()})
    write_csv(args.out / "reconstruction.csv", reconstruction)
    np.savez_compressed(args.out / "predictions.npz", **arrays)


if __name__ == "__main__":
    main()

