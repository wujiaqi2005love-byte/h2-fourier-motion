"""Offline Fourier curve fitting and XYZ forecasting on local H2 recordings."""
import argparse
import csv
from dataclasses import dataclass
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from data import HISTORY, HORIZON, STRIDE, make_splits, synthetic

POSE = "observation.left_arm.ee_pose_C"
SPECS = {"Direct XYZ": ("direct", 0), "Fourier K3": ("fourier", 3),
         "Fourier K6": ("fourier", 6), "Drift + Fourier K3": ("drift", 3),
         "Drift + Fourier K6": ("drift", 6)}


@dataclass
class Recording:
    episode: int
    xyz: np.ndarray
    valid: np.ndarray
    edges: np.ndarray
    phase: np.ndarray

    def for_split(self):
        return self.episode, self.xyz, self.valid, self.edges, self.phase

    def continuous_runs(self):
        breaks = np.flatnonzero(~(self.edges & self.valid[:-1] & self.valid[1:])) + 1
        for indexes in np.split(np.arange(len(self.xyz)), breaks):
            if len(indexes) >= HISTORY + HORIZON and self.valid[indexes].all():
                yield int(indexes[0]), self.xyz[indexes]


def load_recordings(path):
    import pyarrow.parquet as pq

    columns = [POSE, POSE + ".valid", "frame_index", "timestamp", "annotation.phase",
               "recording.segment_id", "recording.original_grid_frame"]
    result = []
    with ZipFile(path) as archive:
        entries = archive.namelist()
        info = json.loads(archive.read(next(n for n in entries if n.endswith("/meta/info.json"))))
        schema = json.loads(archive.read(next(n for n in entries if n.endswith("/meta/va_schema.json"))))
        field = schema["fields"][POSE]
        if info["robot_type"] != "unitree_h2" or field["shape"] != [16] or field["unit"] != "row-major homogeneous matrix; m":
            raise ValueError("Expected H2 torso-frame homogeneous poses in metres")
        fps = float(info["fps"])
        members = sorted(n for n in entries if "/data/" in n and n.endswith(".parquet"))
        for member in members:
            table = pq.read_table(io.BytesIO(archive.read(member)), columns=columns, use_threads=False)
            data = table.to_pydict()
            index = np.argsort(data["frame_index"], kind="stable")
            pose = np.asarray(data[POSE], dtype=np.float64)[index].reshape(-1, 4, 4)
            xyz = pose[:, :3, 3].astype(np.float32, copy=True)
            flags = np.asarray(data[POSE + ".valid"])[index].reshape(-1, 4, 4)[:, :3, 3]
            valid = (flags > .5).all(1) & np.isfinite(xyz).all(1)
            frame, original, segment, time = (np.asarray(data[name])[index] for name in
                ("frame_index", "recording.original_grid_frame", "recording.segment_id", "timestamp"))
            dt = np.diff(time)
            edges = ((np.diff(frame) == 1) & (np.diff(original) == 1) &
                     (segment[:-1] == segment[1:]) & (dt > 0) & (dt < 1.5 / fps))
            episode = int(Path(member).stem.split("_")[-1])
            result.append(Recording(episode, xyz, valid, edges,
                                    np.asarray(data["annotation.phase"])[index]))
    return result, fps, field


def synthetic_recordings():
    """Smooth three-axis demo trajectories generated from synthetic joint curves."""
    episodes, fps = synthetic()
    recordings = []
    for episode, q, valid, edges, phase in episodes:
        xyz = np.column_stack((
            .34 + .06 * np.sin(q[:, 0]) + .04 * np.sin(q[:, 3]),
            -.13 + .10 * np.sin(q[:, 1] + q[:, 2]),
            .32 + .10 * np.sin(q[:, 3]) + .025 * np.sin(q[:, 4] + q[:, 5]),
        )).astype(np.float32)
        recordings.append(Recording(episode, xyz, valid, edges, phase))
    return recordings, fps, {"unit": "m", "source": "synthetic XYZ", "frame": "illustrative"}


def fourier_design(t, k, kind):
    """Columns learn real sine/cosine amplitudes, plus a DC or open-curve term."""
    angle = 2 * torch.pi * t[:, None] * torch.arange(1, k + 1, dtype=t.dtype, device=t.device)
    if kind == "drift":
        return torch.cat((t[:, None], angle.sin(), angle.cos() - 1), dim=1)
    if kind == "drift_free_start":
        return torch.cat((torch.ones_like(t[:, None]), t[:, None], angle.sin(), angle.cos()), dim=1)
    return torch.cat((torch.ones_like(t[:, None]), angle.sin(), angle.cos()), dim=1)


def curve_rmse(error):
    return error.square().sum(dim=-1).mean().sqrt()


def fit_coefficients(xyz, k, kind):
    """Optimize one coefficient matrix directly, with observed target curve XYZ."""
    target = torch.as_tensor(xyz, dtype=torch.float64)
    relative = target - target[:1]
    t = torch.linspace(0, 1, len(target), dtype=target.dtype)
    design = fourier_design(t, k, kind)
    coefficients = nn.Parameter(torch.zeros(design.shape[1], 3, dtype=target.dtype))
    optimizer = torch.optim.LBFGS([coefficients], lr=1., max_iter=100, tolerance_grad=1e-11,
                                tolerance_change=1e-15, line_search_fn="strong_wolfe")
    optimizer.param_groups[0]["max_iter"] = 1
    optimizer.param_groups[0]["max_eval"] = 5
    # Record accepted coefficient updates, excluding line-search probes.
    rmse_log = []
    for _ in range(45):
        with torch.no_grad():
            rmse_log.append(float(curve_rmse(design @ coefficients - relative) * 1000))
        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = (design @ coefficients - relative).square().mean()
            loss.backward()
            return loss
        optimizer.step(closure)
        if len(rmse_log) > 2 and abs(rmse_log[-1] - rmse_log[-2]) < 1e-6:
            break
    with torch.no_grad():
        fitted = design @ coefficients + target[:1]
        final = float(curve_rmse(fitted - target) * 1000)
        reference = design @ torch.linalg.lstsq(design, relative).solution + target[:1]
        optimum = float(curve_rmse(reference - target) * 1000)
        if abs(final - optimum) > .003:
            raise RuntimeError(f"Iterative fit disagrees with least squares: {final} vs {optimum} mm")
    return fitted.numpy(), coefficients.detach().numpy(), rmse_log + [final], optimum


class Forecaster(nn.Module):
    """Same history encoder for direct XYZ or an entire Fourier curve."""
    def __init__(self, kind, k):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Sequential(nn.Linear(HISTORY * 6 + 3, 64), nn.GELU(),
                                     nn.Linear(64, 64), nn.GELU(), nn.Dropout(.05))
        t = torch.arange(1, HORIZON + 1, dtype=torch.float32) / HORIZON
        if kind == "direct":
            count = HORIZON
        else:
            if kind == "fourier":
                # Use the 20 unique future points of a discrete Fourier period.
                # Pure Fourier has a free intercept and a periodic implicit endpoint.
                t = torch.arange(HORIZON, dtype=torch.float32) / HORIZON
            basis = fourier_design(t, k, kind)
            count = basis.shape[1]
            self.register_buffer("basis", basis)
        self.count = count
        self.head = nn.Linear(64, 3 * count)

    def forward(self, x, return_coefficients=False):
        anchor = x[:, -1:]
        centered = x - anchor
        difference = torch.diff(x, dim=1, prepend=x[:, :1])
        features = torch.cat((centered, difference * 4), dim=-1).flatten(1)
        encoded = self.encoder(torch.cat((features, anchor[:, 0]), dim=-1))
        coeff = self.head(encoded).reshape(len(x), self.count, 3)
        delta = coeff if self.kind == "direct" else self.basis @ coeff
        prediction = anchor + delta
        return (prediction, coeff) if return_coefficients else prediction


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def train_model(kind, k, seed, name, train, val, scale, epochs, batch):
    torch.manual_seed(seed)
    sampler = torch.Generator().manual_seed(seed)
    model = Forecaster(kind, k)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    best_val = float("inf")
    logs = []
    for epoch in range(1, epochs+1):
        model.train()
        total = 0.
        for idx in torch.randperm(len(train), generator=sampler).split(batch):
            series = train[idx]
            estimate = model(series[:, :HISTORY])
            loss = nn.functional.mse_loss(estimate, series[:, HISTORY:])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(idx)
        scheduler.step()
        model.eval()
        with torch.inference_mode():
            errors = torch.cat([model(x[:, :HISTORY]) - x[:, HISTORY:] for x in val.split(batch)])
            val_mm = float(curve_rmse(errors * scale) * 1000)
        if val_mm < best_val:
            best_val = val_mm
            weights = {name: value.clone() for name, value in model.state_dict().items()}
            best_epoch = epoch
        logs.append({"model": name, "seed": seed, "epoch": epoch, "mse_normalized": total / len(train),
                     "val_xyz_rmse_mm": val_mm})
        if epoch == 1 or epoch % 6 == 0:
            print(f"{name} seed {seed} epoch {epoch}: val XYZ RMSE {val_mm:.2f} mm", flush=True)
    model.load_state_dict(weights)
    return model.eval(), logs, best_epoch, best_val


def measure(name, seed, xyz, raw, hz, epoch=0, best_val=None):
    truth = raw[:, HISTORY:]
    error = (xyz - truth) * 1000
    edge = raw[:, HISTORY-1:HISTORY]
    pace = torch.diff(torch.cat((edge, xyz), dim=1), dim=1)
    pace -= torch.diff(torch.cat((edge, truth), dim=1), dim=1)
    return {"model": name, "seed": seed, "best_epoch": epoch, "val_rmse_mm": best_val,
            "xyz_rmse_mm": float(curve_rmse(error)),
            "mean_distance_mm": float(error.norm(dim=-1).mean()),
            "final_rmse_mm": float(curve_rmse(error[:, -1])),
            "velocity_rmse_mm_s": float(curve_rmse(pace * (1000 * hz)))}


def make_pair_summary(predictions, metrics, raw, episode):
    truth = raw[:, HISTORY:].numpy().astype(np.float64)
    ids = np.unique(episode)
    masks = [episode == i for i in ids]
    random = np.random.default_rng(67).integers(len(ids), size=(4000, len(ids)))
    count = np.array([mask.sum() for mask in masks])[random].sum(1)
    summary, samples = {}, {}
    for model in sorted({row["model"] for row in metrics}):
        rows = [row for row in metrics if row["model"] == model]
        runs = [predictions[f"{row['seed']}::{model}"] for row in rows]
        err = ((np.stack(runs) - truth) * 1000) ** 2
        by_window = err.sum(-1).mean(-1)
        sums = np.stack([by_window[:, mask].sum(1) for mask in masks], axis=1)
        samples[model] = np.sqrt(sums[:, random].sum(2) / count).mean(0)
        summary[model] = {key: float(np.mean([row[key] for row in rows])) for key in
                          ("xyz_rmse_mm", "mean_distance_mm", "final_rmse_mm", "velocity_rmse_mm_s")}
        if rows[0]["val_rmse_mm"] is not None:
            summary[model]["val_rmse_mm"] = float(np.mean([row["val_rmse_mm"] for row in rows]))
    for name, result in summary.items():
        result["delta_vs_direct_mm"] = result["xyz_rmse_mm"] - summary["Direct XYZ"]["xyz_rmse_mm"]
        result["ci95_vs_direct_mm"] = np.quantile(samples[name]-samples["Direct XYZ"], [.025, .975]).tolist()
    return dict(sorted(summary.items(), key=lambda item: item[1]["xyz_rmse_mm"]))


def fit_test_segments(recordings, test_ids, out):
    rows = []
    examples = {}
    segments = [(rec.episode, start, xyz) for rec in recordings if rec.episode in test_ids
                for start, xyz in rec.continuous_runs()]
    exemplar = sorted(segments, key=lambda item: len(item[2]))[len(segments)//2][:2]
    for episode, start, xyz in segments:
        for kind in ("fourier", "drift_free_start"):
            for k in (4, 8, 16):
                fit, coeff, trace, optimum = fit_coefficients(xyz, k, kind)
                rows.append({"episode": episode, "segment_start": start, "frames": len(xyz), "kind": kind,
                             "harmonics": k, "start_rmse_mm": trace[0], "xyz_rmse_mm": trace[-1],
                             "endpoint_rmse_mm": float(np.sqrt(np.mean(np.sum((fit[[0,-1]]-xyz[[0,-1]])**2, axis=1)))*1000),
                             "ls_rmse_mm": optimum, "iterations": len(trace)-1})
                if (episode, start) == exemplar:
                    examples["xyz"] = xyz
                    examples["sample"] = np.array(exemplar)
                    examples[f"fit::{kind}::{k}"] = fit
                    examples[f"trace::{kind}::{k}"] = np.array(trace)
                    examples[f"coeff::{kind}::{k}"] = coeff
    np.savez_compressed(out / "whole_example.npz", **examples)
    write_rows(out / "whole_curve.csv", rows)
    grouped = []
    for kind in ("fourier", "drift_free_start"):
        for k in (4, 8, 16):
            members = [r for r in rows if r["kind"] == kind and r["harmonics"] == k]
            grouped.append({"kind": kind, "harmonics": k, "segments": len(members),
                            "pooled_xyz_rmse_mm": float(np.sqrt(np.average(
                                [r["xyz_rmse_mm"]**2 for r in members], weights=[r["frames"] for r in members]))),
                            "median_xyz_rmse_mm": float(np.median([r["xyz_rmse_mm"] for r in members])),
                            "endpoint_pooled_rmse_mm": float(np.sqrt(np.mean(
                                [r["endpoint_rmse_mm"]**2 for r in members])))})
    write_rows(out / "whole_curve_summary.csv", grouped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--zip", type=Path, help="local H2 LeRobot ZIP archive")
    sources.add_argument("--synthetic", action="store_true")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[21, 37])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.threads) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use positive epochs, batch and threads, and unique seeds")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.synthetic:
        recordings, hz, field = synthetic_recordings()
    else:
        recordings, hz, field = load_recordings(args.zip)
    splits, ids = make_splits([r.for_split() for r in recordings])
    meta = {"source": "synthetic" if args.synthetic else str(args.zip), "pose": field, "fps": hz, "stride": STRIDE,
            "input": HISTORY, "forecast": HORIZON, "episodes_read": len(recordings),
            "frames_read": sum(len(r.xyz) for r in recordings),
            "valid_positions": sum(int(r.valid.sum()) for r in recordings),
            "ids": ids,
            "windows": {name: len(data[0]) for name, data in splits.items()},
            "seeds": args.seeds, "epochs": args.epochs, "batch": args.batch, "threads": args.threads}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "checkpoints").mkdir()
    print(json.dumps({k: meta[k] for k in ("frames_read", "valid_positions", "windows")}), flush=True)
    fit_test_segments(recordings, set(ids["test"]), args.out)
    train_raw, val_raw, raw = (torch.from_numpy(splits[key][0]) for key in ("train", "val", "test"))
    observed = train_raw[:, :HISTORY]
    mean = observed.mean(dim=(0, 1))
    scale = observed.std(dim=(0, 1)).clamp_min(1e-5)
    train, val = (train_raw - mean) / scale, (val_raw - mean) / scale
    histories = (raw[:, :HISTORY] - mean) / scale
    index = splits["test"][1]
    anchor = raw[:, HISTORY-1:HISTORY]
    rolling_velocity = (anchor - raw[:, HISTORY-5:HISTORY-4]) / 4
    baseline = {"Hold": anchor.expand(-1, HORIZON, -1),
                "Linear extrapolation": anchor + torch.arange(1, HORIZON+1)[None,:,None] * rolling_velocity}
    predictions = {"raw": raw.numpy(), "index": index}
    metrics = []
    for name, guess in baseline.items():
        metrics.append(measure(name, "analytic", guess, raw, hz))
        predictions[f"analytic::{name}"] = guess.numpy()
    curves = []
    for seed in meta["seeds"]:
        for name, (kind, k) in SPECS.items():
            model, log, epoch, best = train_model(kind, k, seed, name, train, val, scale, meta["epochs"], meta["batch"])
            with torch.inference_mode():
                pred, coef = zip(*(model(chunk, return_coefficients=True) for chunk in histories.split(meta["batch"])))
                xyz = torch.cat(pred) * scale + mean
            metrics.append(measure(name, seed, xyz, raw, hz, epoch, best))
            predictions[f"{seed}::{name}"] = xyz.numpy()
            if kind != "direct":
                predictions[f"{seed}::coeff::{name}"] = torch.cat(coef).numpy()
            curves.extend(log)
            torch.save({"kind": kind, "k": k, "weights": model.state_dict(), "mean": mean, "scale": scale},
                       args.out / "checkpoints" / f"{seed}_{name.replace(' ', '_').replace('+', 'plus')}.pt")
            write_rows(args.out / "prediction_metrics.csv", metrics)
            write_rows(args.out / "learning.csv", curves)
            print(f"Test {name} seed {seed}: {metrics[-1]['xyz_rmse_mm']:.2f} mm", flush=True)
    np.savez_compressed(args.out / "predictions.npz", **predictions)
    summary = make_pair_summary(predictions, metrics, raw, index[:, 0])
    (args.out / "prediction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()


