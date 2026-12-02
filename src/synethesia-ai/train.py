"""
train.py - train the simple CNN from the diagram on the windows produced by preprocess.py.

Run after `python preprocess.py ...` has built the cache:
    python train.py --dynamic_dir "<folder with arousal.csv + valence.csv>" --cache_dir data/cache
Add --gru to include the optional GRU block.

Pipeline (each part is marked in the code):
  [DATA]       time windows + batches ............ preprocess.make_loaders
  [MODEL]      conv32 -> conv64 -> pooling -> (GRU) -> Dense(2)
  [LOSS]       how wrong are the predictions? .... loss_fn (MSE + CCC)
  [BACKPROP]   which weights caused the error? ... loss.backward()
  [OPTIMIZER]  nudge the weights ................. opt.step()
  [EARLY STOP] stop when validation stops improving
"""
import argparse

import numpy as np
import torch
import torch.nn as nn

from preprocess import aggregate_by_song, make_loaders


# =========================================== MODEL ========================================
def conv_block(c_in, c_out):
    """Conv2D -> BatchNorm -> ReLU -> MaxPool (the labelled boxes in the diagram)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),  # slide c_out small 3x3 pattern detectors over the image
        nn.BatchNorm2d(c_out),                             # keep the numbers in a stable range
        nn.ReLU(),                                         # keep positive evidence, zero out the rest
        nn.MaxPool2d(2),                                   # shrink 2x, keeping the strongest response
    )


class EmotionCNN(nn.Module):
    def __init__(self, use_gru=False, dropout=0.3):
        super().__init__()
        self.use_gru = use_gru
        self.conv1 = conv_block(1, 32)      # 2D Convolution, 32 filters   (input: 1 x 64 mels x 129 frames)
        self.conv2 = conv_block(32, 64)     # 2D Convolution, 64 filters   (-> 64 x 16 x 32)
        if use_gru:
            self.gru = nn.GRU(input_size=64, hidden_size=64, batch_first=True)   # optional GRU
        self.drop = nn.Dropout(dropout)     # randomly silences units while training -> less overfitting
        self.dense = nn.Linear(64, 2)       # Dense(2), linear activation: [valence, arousal]

    def forward(self, x):                   # x: (batch, 1, 64, 129)
        x = self.conv2(self.conv1(x))       # (batch, 64, 16, 32)
        if self.use_gru:
            # Average over frequency ONLY so a time sequence survives, then let the GRU read it in order.
            x = x.mean(dim=2).transpose(1, 2)    # (batch, 32 time steps, 64 features)
            _, h = self.gru(x)
            x = h[-1]                             # (batch, 64)
        else:
            x = x.mean(dim=(2, 3))                # Global Average Pooling: one number per filter -> (batch, 64)
        return self.dense(self.drop(x))           # (batch, 2)


# ============================================ LOSS ========================================
def ccc_per_dim(p, t):
    """Concordance correlation coefficient, one value per output (valence, arousal)."""
    pm, tm = p.mean(0), t.mean(0)
    pv, tv = p.var(0, unbiased=False), t.var(0, unbiased=False)
    cov = ((p - pm) * (t - tm)).mean(0)
    return 2 * cov / (pv + tv + (pm - tm) ** 2 + 1e-8)


def loss_fn(pred, target):
    """MSE (be close) + (1 - CCC) (move together with the truth AND have the right spread)."""
    mse = nn.functional.mse_loss(pred, target)
    return mse + (1 - ccc_per_dim(pred, target).mean())


# ========================================== EVALUATION ====================================
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    P, T, S = [], [], []
    for x, y, sid in loader:
        P.append(model(x.to(device)).cpu())
        T.append(y)
        S.append(sid)
    return torch.cat(P).numpy(), torch.cat(T).numpy(), torch.cat(S).numpy()


def metrics(p, t):
    out = {}
    for i, name in enumerate(("valence", "arousal")):
        pi, ti = p[:, i], t[:, i]
        out[name] = {
            "RMSE": float(np.sqrt(np.mean((pi - ti) ** 2))),
            "Pearson r": float(np.corrcoef(pi, ti)[0, 1]),
            "CCC": float(2 * np.cov(pi, ti, bias=True)[0, 1] / (pi.var() + ti.var() + (pi.mean() - ti.mean()) ** 2)),
        }
    return out


def print_metrics(title, m):
    print(f"\n{title}")
    for dim, vals in m.items():
        print(f"  {dim:8s} " + "  ".join(f"{k} {v:6.3f}" for k, v in vals.items()))


# ============================================ MAIN ========================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dynamic_dir", required=True)
    ap.add_argument("--cache_dir", default="./deam_cache")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8, help="early-stopping patience (epochs)")
    ap.add_argument("--train_stride", type=int, default=2, help="2 = use every other label for training (faster)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gru", action="store_true", help="add the optional GRU block")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="best.pt")


    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    # [DATA] time windows -> batches
    loaders = make_loaders(args.dynamic_dir, args.cache_dir, args.batch_size, args.workers, args.train_stride)

    model = EmotionCNN(use_gru=args.gru).to(device)
    print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)    # [OPTIMIZER]
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)

    best_val, bad_epochs = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        # ----- one pass over the training data -----
        model.train()
        total, n = 0.0, 0
        for x, y, _ in loaders["train"]:
            x, y = x.to(device), y.to(device)
            pred = model(x)                  # 1. FORWARD: spectrogram -> predicted [valence, arousal]
            loss = loss_fn(pred, y)          # 2. LOSS: one number = how wrong
            opt.zero_grad()                  #    clear gradients from the previous batch
            loss.backward()                  # 3. BACKPROPAGATION: blame each weight for the error
            opt.step()                       # 4. UPDATE: nudge every weight to reduce the loss
            total += loss.item() * len(x)
            n += len(x)

        # ----- check on unseen validation songs -----
        P, T, _ = predict(model, loaders["val"], device)
        val_loss = loss_fn(torch.from_numpy(P), torch.from_numpy(T)).item()
        sched.step(val_loss)
        v = metrics(P, T)
        print(f"epoch {epoch:2d} | train loss {total / n:.4f} | val loss {val_loss:.4f} | "
              f"val CCC valence {v['valence']['CCC']:.3f} arousal {v['arousal']['CCC']:.3f}")

        # ----- [EARLY STOPPING] -----
        if val_loss < best_val - 1e-4:
            best_val, bad_epochs = val_loss, 0
            torch.save(model.state_dict(), args.out)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping: no improvement for {args.patience} epochs")
                break

    # ----- final test with the best weights -----
    model.load_state_dict(torch.load(args.out, map_location=device))
    P, T, S = predict(model, loaders["test"], device)

    mean_pred = np.tile(np.mean([it[2] for it in loaders["train"].dataset.items], axis=0), (len(T), 1))
    print("\nBaseline (always predict the training mean) RMSE: "
          f"valence {np.sqrt(np.mean((mean_pred[:, 0] - T[:, 0]) ** 2)):.3f}, "
          f"arousal {np.sqrt(np.mean((mean_pred[:, 1] - T[:, 1]) ** 2)):.3f}")
    print_metrics("TEST - window level (every 0.5 s label)", metrics(P, T))
    Ps, Ts = aggregate_by_song(P, T, S)
    np.savez(args.out.replace(".pt", "_preds.npz"), Ps=Ps, Ts=Ts)
    print_metrics(f"TEST - song level (averaged over each song's windows, {len(Ps)} songs)", metrics(Ps, Ts))

     # song-level mean baseline (same train-mean guess, scored against song averages)
    train_mean = np.mean([it[2] for it in loaders["train"].dataset.items], axis=0)
    print("Song-level baseline RMSE: "
          f"valence {np.sqrt(np.mean((train_mean[0] - Ts[:, 0]) ** 2)):.3f}, "
          f"arousal {np.sqrt(np.mean((train_mean[1] - Ts[:, 1]) ** 2)):.3f}")

    # save song-level predictions for the scatter plots
    np.savez(args.out.replace(".pt", "_preds.npz"), Ps=Ps, Ts=Ts)


if __name__ == "__main__":
    main()
