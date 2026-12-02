"""
eval_plots.py - compare CNN and CNN+GRU checkpoints on the test set; plot RMSE + CCC.

Run from the project root:
    python src/synethesia-ai/eval_plots.py \
        --dynamic_dir "data/annotations/annotations averaged per song/dynamic (per second annotations)" \
        --cache_dir data/cache --cnn best.pt --gru gru.pt --out_dir plots
Optional: add --cnn_log cnn.log --gru_log gru.log to also get training curves.
"""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from preprocess import aggregate_by_song, make_loaders
from train import EmotionCNN, metrics, predict

COL = {"CNN": "#1f77b4", "CNN+GRU": "#d95f02", "baseline": "#9a9a9a"}
DIMS = ["valence", "arousal"]


def ccc(p, t):
    return 2 * np.cov(p, t, bias=True)[0, 1] / (p.var() + t.var() + (p.mean() - t.mean()) ** 2)


def rmse(p, t):
    return float(np.sqrt(np.mean((p - t) ** 2)))


def bars(res, base, metric, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, level in zip(axes, ("window", "song")):
        series = []
        if metric == "RMSE":
            series.append(("baseline", [base[level][d] for d in DIMS]))
        for name in res:
            series.append((name, [res[name][level][d][metric] for d in DIMS]))
        w = 0.8 / len(series)
        for k, (name, vals) in enumerate(series):
            b = ax.bar(np.arange(2) + k * w, vals, w, color=COL[name], label=name)
            ax.bar_label(b, fmt="%.3f", fontsize=9)
        ax.set_xticks(np.arange(2) + w * (len(series) - 1) / 2)
        ax.set_xticklabels(DIMS)
        ax.set_title("Window level (every 0.5 s)" if level == "window" else "Song level")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(metric)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

CMAP = {"CNN": "Blues", "CNN+GRU": "Oranges"}

def scatters(preds, path, level="window"):
    xlabel = ("human rating (3-s window)" if level == "window"
              else "human rating (song average)")
    fig, axes = plt.subplots(len(preds), 2, figsize=(12, 5.2 * len(preds)), squeeze=False)
    for r, (name, (Ps, Ts)) in enumerate(preds.items()):
        for c, dim in enumerate(DIMS):
            p, t, ax = Ps[:, c], Ts[:, c], axes[r][c]
            lo, hi = min(p.min(), t.min()), max(p.max(), t.max())
            ax.hexbin(t, p, gridsize=40, bins="log", mincnt=1,
                      cmap=CMAP[name], extent=(lo, hi, lo, hi))
            ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect")
            ax.set(title=f"{name} {dim}: RMSE {rmse(p, t):.3f}, CCC {ccc(p, t):.3f}",
                   xlabel=xlabel, ylabel="predicted", xlim=(lo, hi), ylim=(lo, hi))
            ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def error_hist(song_preds, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for c, dim in enumerate(DIMS):
        for name, (Ps, Ts) in song_preds.items():
            err = np.abs(Ps[:, c] - Ts[:, c])
            axes[c].hist(err, bins=25, alpha=0.55, color=COL[name],
                         label=f"{name} (median {np.median(err):.3f})")
        axes[c].set(title=f"{dim}: per-song absolute error", xlabel="|predicted - human|")
        axes[c].legend()
        axes[c].grid(alpha=0.25)
    axes[0].set_ylabel("number of songs")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


EPOCH = re.compile(r"epoch\s+(\d+) \| train loss ([\d.]+) \| val loss ([\d.]+) \| "
                   r"val CCC valence ([-\d.]+) arousal ([-\d.]+)")


def training_curves(logs, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, f in logs.items():
        ep = np.array([[float(x) for x in m.groups()] for m in map(EPOCH.search, open(f)) if m])
        best = int(np.argmin(ep[:, 2]))
        ax[0].plot(ep[:, 0], ep[:, 1], "--", color=COL[name], alpha=0.6, label=f"{name} train")
        ax[0].plot(ep[:, 0], ep[:, 2], color=COL[name], label=f"{name} val")
        ax[1].plot(ep[:, 0], ep[:, 3], color=COL[name], label=name)
        ax[2].plot(ep[:, 0], ep[:, 4], color=COL[name], label=name)
        for a, col in zip(ax, (2, 3, 4)):
            a.plot(ep[best, 0], ep[best, col], "o", color=COL[name], ms=9, mfc="none", mew=2)
    ax[0].set(title="Loss (lower is better)", xlabel="epoch")
    ax[1].set(title="Validation CCC, valence (higher is better)", xlabel="epoch")
    ax[2].set(title="Validation CCC, arousal (higher is better)", xlabel="epoch")
    for a in ax:
        a.grid(alpha=0.25)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dynamic_dir", required=True)
    ap.add_argument("--cache_dir", default="data/cache")
    ap.add_argument("--cnn", default="best.pt")
    ap.add_argument("--gru", default="gru.pt")
    ap.add_argument("--cnn_log")
    ap.add_argument("--gru_log")
    ap.add_argument("--out_dir", default="plots")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    loaders = make_loaders(a.dynamic_dir, a.cache_dir, batch_size=64, num_workers=0, train_stride=2)
    train_mean = np.mean([it[2] for it in loaders["train"].dataset.items], axis=0)

    res, song_preds, base = {}, {}, {}
    loss_parts = {}
    for name, weights, use_gru in (("CNN", a.cnn, False), ("CNN+GRU", a.gru, True)):
        model = EmotionCNN(use_gru=use_gru).to(device)
        model.load_state_dict(torch.load(weights, map_location=device))
        P, T, S = predict(model, loaders["test"], device)
        Ps, Ts = aggregate_by_song(P, T, S)
        mse = float(np.mean((P - T) ** 2))
        cc = float(np.mean([ccc(P[:, i], T[:, i]) for i in range(2)]))
        loss_parts[name] = (mse, 1 - cc)
        res[name] = {"window": metrics(P, T), "song": metrics(Ps, Ts)}
        song_preds[name] = (Ps, Ts)
        base = {"window": {d: rmse(train_mean[i], T[:, i]) for i, d in enumerate(DIMS)},
                "song": {d: rmse(train_mean[i], Ts[:, i]) for i, d in enumerate(DIMS)}}
        print(name, {lvl: {d: {k: round(v, 3) for k, v in m.items()} for d, m in res[name][lvl].items()}
                     for lvl in res[name]})

    bars(res, base, "RMSE", "Test RMSE (lower is better)", out / "1_rmse.png")
    bars(res, base, "CCC", "Test CCC (higher is better, 1 = perfect)", out / "2_ccc.png")
    scatters(song_preds, out / "3_scatter.png")
    error_hist(song_preds, out / "4_error_hist.png")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for k, (name, (m, c)) in enumerate(loss_parts.items()):
        ax.bar(k, m, color="#555555", label="MSE part" if k == 0 else None)
        ax.bar(k, c, bottom=m, color=COL[name], alpha=0.8,
               label="(1 - CCC) part" if k == 0 else None)
        ax.text(k, m + c + 0.01, f"{m + c:.3f}", ha="center")
    ax.set_xticks(range(len(loss_parts)))
    ax.set_xticklabels(loss_parts)
    ax.set(ylabel="test loss (lower is better)", title="Test loss = MSE + (1 - CCC)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "6_test_loss.png", dpi=150)
    plt.close(fig)
    if a.cnn_log and a.gru_log:
        training_curves({"CNN": a.cnn_log, "CNN+GRU": a.gru_log}, out / "5_training_curves.png")
    print("saved to", out.resolve())