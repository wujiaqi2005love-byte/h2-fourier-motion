"""Render figures and paired, episode-level uncertainty from a completed run."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MAIN = ["Time", "DCT-K8", "ATFML", "Fixed fusion"]
MODELS = ["Hold", "Linear", "Time", "DCT-K4", "DCT-K8", "DCT-K16", "Fixed fusion", "ATFML"]
COLORS = dict(zip(MODELS, ["#78828d", "#9b8c7f", "#2868b2", "#c3a16c", "#bb741d",
                            "#83531c", "#8e6ba3", "#008578"]))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save(figure, dest, filename):
    figure.savefig(dest / filename, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def forecast_figure(dest, meta, raw, measured, predictions, index, phases):
    # Select a test episode by measured motion only, independent of model errors.
    ep_ids = np.unique(index[:, 0])
    movement = np.sqrt(np.mean(np.diff(measured, axis=1) ** 2, axis=(1, 2)))
    activity = np.array([(movement[index[:, 0] == ep] ** 2).mean() for ep in ep_ids])
    ep = ep_ids[np.argsort(activity)[len(activity) // 2]]
    eligible = np.flatnonzero(index[:, 0] == ep)
    win = eligible[np.argmax(movement[eligible])]
    jids = np.argsort(np.ptp(raw[win], axis=0))[-3:][::-1]
    fs = meta["fps"]
    past_count = meta["history"]
    t = np.arange(1 - past_count, meta["horizon"] + 1) / fs
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10.2, 7.2), layout="constrained")
    for i, j in enumerate(jids):
        ax = axes[i]
        ax.axvspan(0, t[-1], color="#eaf3f5")
        ax.plot(t, raw[win, :, j], color="#232832", linewidth=2.4, label="Measured")
        for name in MAIN[:3]:
            y = np.r_[raw[win, past_count - 1, j], predictions[name][0, win, :, j]]
            ax.plot(t[past_count - 1:], y, color=COLORS[name], label=name, linewidth=1.6)
        ax.set_ylabel(meta["joints"][j].removeprefix("left_").replace("_", " ") + "\n(deg)")
    axes[0].legend(ncol=4, loc="best")
    axes[-1].set_xlabel("Seconds from last observed frame")
    fig.suptitle(f"H2 left-arm forecast | episode {ep:03d}, window start {index[win, 1]}, "
                 f"seed {meta['seeds'][0]} (phase: {phases[win]})")
    save(fig, dest, "01_forecast.png")
    return win, jids[0]


def spectrum_figure(dest, meta, raw, win, joint):
    q = raw[win, :, joint]
    fs = meta["fps"]
    t = np.arange(len(q)) / fs
    # 20 samples per Hann window, 4-sample hop, 64-point real FFT.
    nperseg, nfft = 20, 64
    starts = np.arange(0, len(q) - nperseg + 1, 4)
    window = np.hanning(nperseg + 1)[:-1]
    frames = (q - q.mean())[starts[:, None] + np.arange(nperseg)]
    z = np.fft.rfft(frames * window, n=nfft, axis=1).T / window.sum()
    f = np.fft.rfftfreq(nfft, d=1 / fs)
    time = (starts + nperseg / 2) / fs
    horizon = meta["horizon"]
    future = q[-horizon:] - q[-horizon - 1]
    positions = np.arange(horizon) + .5
    frequencies = np.arange(horizon)[:, None]
    basis = np.sqrt(2 / horizon) * np.cos(np.pi / horizon * frequencies * positions)
    basis[0] /= np.sqrt(2)
    c = np.abs(basis @ future)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.9), layout="constrained")
    a.stem(np.arange(horizon), c, basefmt=" ")
    a.axvspan(-.5, 7.5, alpha=.12, color="#008578", label="First 8 coefficients")
    a.set(xlabel="DCT coefficient index", ylabel="Magnitude (deg)", title="Measured future · DCT")
    a.legend()
    heat = b.pcolormesh(time, f, 20 * np.log10(np.maximum(np.abs(z), 1e-6)),
                        shading="nearest", cmap="magma")
    b.axvline(t[meta["history"] - 1], color="white", linestyle="--", linewidth=1.4)
    b.set(xlabel="Seconds from window start", ylabel="Frequency (Hz)", title="Measured window · STFT")
    fig.colorbar(heat, ax=b, label="Magnitude (dB re 1 deg)")
    fig.suptitle(meta["joints"][joint].replace("_", " ").title())
    save(fig, dest, "02_spectrum_stft.png")


def reconstruction_figure(dest, rows, metrics):
    k = [int(row["k"]) for row in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    a.plot(k, [float(row["rmse_deg"]) for row in rows], "o-", color="#2868b2")
    a.set(xlabel="Retained coefficients K", ylabel="RMSE (deg)", xticks=k,
          title="Reconstruction of measured futures")
    sweep = [4, 8, 16]
    b.plot(sweep, [np.mean([float(row["rmse_deg"]) for row in metrics if row["model"] == f"DCT-K{i}"])
                   for i in sweep], "o-", color="#bb741d")
    b.set(xlabel="History and output coefficients K", ylabel="Test RMSE (deg)", xticks=sweep,
          title="Retrained DCT forecast · mean over seeds")
    save(fig, dest, "03_reconstruction_and_k.png")


def learning_figure(dest, curves, seeds):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4), layout="constrained")
    for name in MAIN:
        histories = [[row for row in curves if row["model"] == name and int(row["seed"]) == seed]
                     for seed in seeds]
        x = [int(row["epoch"]) for row in histories[0]]
        for ax, key in zip(axes, ("train_mse_normalized", "val_rmse_deg")):
            y = np.array([[float(row[key]) for row in history] for history in histories])
            ax.plot(x, y.mean(0), label=name, color=COLORS[name])
            ax.fill_between(x, y.min(0), y.max(0), color=COLORS[name], alpha=.13)
            ax.set_xlabel("Epoch")
    axes[0].set(ylabel="Normalized MSE", yscale="log", title="Training")
    axes[1].set(ylabel="RMSE (deg)", title="Validation")
    axes[1].legend()
    fig.suptitle("Mean learning curves with seed range")
    save(fig, dest, "04_learning.png")


def metrics_figure(dest, metrics, predictions, truth, meta):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.7), layout="constrained")
    for i, name in enumerate(MODELS):
        values = [float(row["rmse_deg"]) for row in metrics if row["model"] == name]
        a.barh(i, np.mean(values), color=COLORS[name], alpha=.85)
        a.scatter(values, np.full(len(values), i), color="#232832", s=13, zorder=3)
    a.set(yticks=range(len(MODELS)), yticklabels=MODELS, xlabel="RMSE (deg)",
          title="Held-out episodes · mean and individual seeds")
    a.invert_yaxis()
    for name in ["Hold", "Linear", *MAIN]:
        y = np.sqrt(np.mean((predictions[name] - truth) ** 2, axis=(1, 3))).mean(0)
        t = np.arange(1, len(y) + 1) / meta["fps"]
        b.plot(t, y, label=name, color=COLORS[name])
    b.set(xlabel="Prediction lead time (s)", ylabel="RMSE (deg)", title="Error by forecast horizon")
    b.legend()
    save(fig, dest, "05_metrics.png")


def gate_figure(dest, meta, gates, bands):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    for ax, values, x, label in [
        (a, gates, np.arange(1, gates.shape[-1] + 1) / meta["fps"], "Prediction lead time (s)"),
        (b, bands, np.arange(bands.shape[-1]), "History DCT coefficient index"),
    ]:
        low, med, high = np.quantile(values, [.1, .5, .9], axis=0)
        ax.fill_between(x, low, high, color="#008578", alpha=.20, label="10th–90th percentile")
        ax.plot(x, med, color="#008578", label="Median")
        ax.set(xlabel=label, ylabel="Weight", ylim=(0, 1) if ax is a else (0, None))
        ax.legend()
    a.set_title("Temporal contribution by forecast step")
    b.set_title("Spectral pooling weights")
    save(fig, dest, "06_atfml_weights.png")


def summarize(dest, metrics, predictions, truth, index):
    # Resample entire episodes, keeping overlapping windows and model predictions paired.
    episode = index[:, 0]
    ids = np.unique(episode)
    choices = np.random.default_rng(94).integers(0, len(ids), (4000, len(ids)))
    counts = np.array([(episode == ep).sum() for ep in ids])[choices].sum(axis=1)
    samples = {}
    result = {}
    for name in MODELS:
        data = [row for row in metrics if row["model"] == name]
        squared = ((predictions[name] - truth) ** 2).mean(axis=(2, 3))
        sums = np.stack([squared[:, episode == ep].sum(axis=1) for ep in ids], axis=1)
        samples[name] = np.sqrt(sums[:, choices].sum(axis=2) / counts).mean(axis=0)
        result[name] = {key: float(np.mean([float(row[key]) for row in data]))
                        for key in ("rmse_deg", "mae_deg", "last_rmse_deg",
                                    "vel_rmse_deg_s", "parameters", "median_ms_batch1")}
        if not np.isfinite(result[name]["median_ms_batch1"]):
            result[name]["median_ms_batch1"] = None
    comparisons = {name: {"delta_deg": result["ATFML"]["rmse_deg"] - result[name]["rmse_deg"],
                          "ci95_deg": np.quantile(samples["ATFML"] - samples[name], [.025, .975]).tolist()}
                   for name in ["Time", "DCT-K8", "Fixed fusion"]}
    (dest / "summary.json").write_text(json.dumps({"means": result, "atfml_minus": comparisons},
                                                indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    dest = run / "figures"
    dest.mkdir(exist_ok=True)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    metrics = read_csv(run / "metrics.csv")
    with np.load(run / "predictions.npz", allow_pickle=False) as values:
        degrees_per_rad = 180 / np.pi
        raw = values["raw"] * degrees_per_rad
        truth = raw[:, meta["history"]:]
        index, phases = values["index"], values["phase"]
        predictions = {name: np.array([values[f"{seed}::{name}"] for seed in
                                       (["analytic"] if name in ("Hold", "Linear") else meta["seeds"])])
                       * degrees_per_rad for name in MODELS}
        gates, bands = (np.concatenate([values[f"{seed}::{key}"] for seed in meta["seeds"]])
                        for key in ("gate", "band"))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .22, "font.size": 10})
    win, joint = forecast_figure(dest, meta, raw, truth, predictions, index, phases)
    spectrum_figure(dest, meta, raw, win, joint)
    reconstruction_figure(dest, read_csv(run / "reconstruction.csv"), metrics)
    learning_figure(dest, read_csv(run / "learning.csv"), meta["seeds"])
    metrics_figure(dest, metrics, predictions, truth, meta)
    gate_figure(dest, meta, gates, bands)
    summarize(run, metrics, predictions, truth, index)


if __name__ == "__main__":
    main()

