"""Draw measured H2 end-effector fits and forecasts from an offline run."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
if font_path.exists():
    font_manager.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "grid.alpha": .21, "font.size": 11,
                     "axes.titleweight": "bold", "axes.grid": True})
DARK, BLUE, TEAL, GOLD = "#273740", "#3d67a6", "#078277", "#b77728"


def save(fig, dest, name):
    fig.savefig(dest / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def whole(run, dest, fit_rows):
    with np.load(run / "whole_example.npz", allow_pickle=False) as archive:
        xyz = archive["xyz"] * 1000
        fit = archive["fit::drift_free_start::8"] * 1000
        period = archive["fit::fourier::8"] * 1000
        trace = archive["trace::drift_free_start::8"]
        episode, start = archive["sample"]
    fig = plt.figure(figsize=(9.7, 6.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.22, 1))
    left = fig.add_subplot(grid[:, 0], projection="3d")
    left.plot(*xyz.T, color=DARK, linewidth=2.2, label="归档末端位置")
    left.plot(*fit.T, color=TEAL, linewidth=1.7, label="漂移 + 傅里叶 · K=8")
    left.plot(*period.T, color=GOLD, alpha=.85, linestyle="--", label="纯傅里叶 · K=8")
    left.scatter(*xyz[[0,-1]].T, c=(BLUE, GOLD), s=25)
    left.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)",
             title=f"实测第 {episode:03d} 段 · 起始行 {start} · {len(xyz)} 帧")
    left.legend(loc="upper left", frameon=False, fontsize=9)
    left.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 30))
    left.view_init(24, -58)
    top = fig.add_subplot(grid[0, 1])
    top.semilogy(np.arange(len(trace)), trace, "o-", markersize=2.8, color=TEAL)
    top.set(xlabel="系数更新次数", ylabel="整段 XYZ RMSE (mm)", title="从零系数开始迭代")
    bottom = fig.add_subplot(grid[1, 1])
    for kind, name, color in (("fourier", "纯傅里叶", GOLD),
                              ("drift_free_start", "漂移 + 傅里叶", TEAL)):
        rows = [r for r in fit_rows if r["kind"] == kind]
        bottom.plot([int(r["harmonics"]) for r in rows],
                    [float(r["pooled_xyz_rmse_mm"]) for r in rows], "o-", color=color, label=name)
    bottom.set(xlabel="谐波对数 K", ylabel="合并 XYZ RMSE (mm)", xticks=[4,8,16],
               title="不同系数数量的整段拟合")
    bottom.legend(frameon=False, fontsize=9)
    fig.suptitle("整段末端曲线拟合 · 优化器可见完整轨迹", fontsize=15, fontweight="bold")
    save(fig, dest, "01_整段曲线拟合.png")


def forecast(run, dest, meta, summary):
    seeds, h, f, hz = meta["seeds"], meta["input"], meta["forecast"], meta["fps"]
    learned = {name: row for name, row in summary.items() if "val_rmse_mm" in row and name != "Direct XYZ"}
    best = min(learned, key=lambda name: learned[name]["val_rmse_mm"])
    with np.load(run / "predictions.npz", allow_pickle=False) as data:
        raw, index = data["raw"] * 1000, data["index"]
        models = ["Direct XYZ", best]
        predictions = {name: np.stack([data[f"{seed}::{name}"] * 1000 for seed in seeds]) for name in models}
    truth = raw[:, h:]
    motion = np.mean(np.linalg.norm(truth - raw[:, h-1:h], axis=-1), axis=1)
    selected = np.argsort(motion, kind="stable")[int(.75 * len(motion))]
    t = np.arange(1-h, f+1)/hz
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9.6, 6.6), layout="constrained")
    colors = [BLUE, TEAL]
    for axis, ax in enumerate(axes):
        ax.axvspan(0, t[-1], color="#e6f2f2")
        ax.plot(t, raw[selected,:,axis], color=DARK, linewidth=2.1, label="归档位置")
        for name, color in zip(models, colors):
            ax.plot(t[h:], predictions[name][0,selected,:,axis], color=color, label=name)
        ax.set_ylabel(f"{'XYZ'[axis]} (mm)")
    axes[0].legend(ncol=3, frameon=False, loc="best")
    axes[-1].set_xlabel("相对最后观测时刻 (s)")
    ep, start = index[selected]
    fig.suptitle(f"只看历史预测未来 · 测试录制 {ep:03d} · 窗口起点 {start} · 种子 {seeds[0]}",
                 fontsize=14, fontweight="bold")
    save(fig, dest, "02_末端预测样例.png")
    return best


def metrics_plot(dest, summary):
    names = [name for name in summary if "val_rmse_mm" in summary[name]]
    ticks = np.arange(len(names))
    names_cn = {"Direct XYZ": "直接输出 XYZ", "Fourier K3": "纯傅里叶 K=3",
                "Fourier K6": "纯傅里叶 K=6", "Drift + Fourier K3": "漂移 + 傅里叶 K=3",
                "Drift + Fourier K6": "漂移 + 傅里叶 K=6"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10,4.4), layout="constrained")
    for ax, key, title, unit in [(left, "xyz_rmse_mm", "末端位置误差", "XYZ RMSE (mm)"),
                                 (right, "velocity_rmse_mm_s", "末端速度误差", "速度 RMSE (mm/s)")]:
        values = [summary[name][key] for name in names]
        colors = [BLUE if name == "Direct XYZ" else TEAL if name.startswith("Drift") else GOLD
                  for name in names]
        ax.barh(ticks, values, color=colors, height=.55)
        ax.set(yticks=ticks, yticklabels=[names_cn[n] for n in names] if ax is left else [],
               xlim=(0,max(values)*1.19), xlabel=unit, title=title)
        for i, value in enumerate(values):
            ax.text(value + max(values)*.015, i, f"{value:.1f}", va="center", color=DARK)
        ax.invert_yaxis()
        ax.yaxis.grid(False)
        ax.set_axisbelow(True)
    fig.suptitle("同一历史编码器，不同轨迹输出头 · 两个种子均值", fontsize=15, fontweight="bold")
    save(fig, dest, "03_预测模型指标.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    dest = run / "figures"
    dest.mkdir(exist_ok=True)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "prediction_summary.json").read_text(encoding="utf-8"))
    with (run / "whole_curve_summary.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    whole(run, dest, rows)
    best = forecast(run, dest, meta, summary)
    metrics_plot(dest, summary)
    print(f"Best Fourier variant by validation RMSE: {best}")


if __name__ == "__main__":
    main()

