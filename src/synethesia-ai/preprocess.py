"""
preprocess.py - DEAM mp3 + DYNAMIC valence/arousal labels -> windowed log-mel examples for a CNN.

Labels: "annotations averaged per song / dynamic (per second annotations)" -> arousal.csv, valence.csv
        (one row per song_id, one column per timestamp 'sample_15000ms', 'sample_15500ms', ...)

Example design (mirrors 01_explore_deam.ipynb):
  * one training example per annotation timestamp t (every 0.5 s, from 15 s onward)
  * input  = CONTEXT_SEC (3 s) of log-mel audio CENTERED on t  -> uses audio from before 15 s as context
  * target = [valence(t), arousal(t)] in [-1, 1]

One-time preprocessing + sanity check:
    python preprocess.py --audio_dir data/MEMD_audio \
        --dynamic_dir "data/annotations/annotations averaged per song/dynamic (per second annotations)" \
        --cache_dir data/cache

In training code:
    from preprocess import make_loaders, aggregate_by_song
    loaders = make_loaders(dynamic_dir, cache_dir, batch_size=64)
    for x, y, song_id in loaders["train"]:     # x: (B,1,64,W)  y: (B,2) = [valence, arousal]
        ...

Requires: numpy pandas librosa torch tqdm  (+ ffmpeg on PATH for reliable mp3 decoding)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ------------------------------- settings (match the notebook) ---------------------------
SR = 22050
N_FFT = 2048
HOP = 512
N_MELS = 64
POWER = 2.0
DB_REF = 1.0
TOP_DB = 80.0
CONTEXT_SEC = 3.0
EXPECTED_LABEL_STEP_SEC = 0.5          # DEAM averaged dynamic labels are 2 Hz; verified against the CSV

FPS = SR / HOP                         # spectrogram frames per second (~43.07)
WIN_FRAMES = int(round(CONTEXT_SEC * FPS)) | 1   # force odd so the window has an exact center frame
CONFIG = dict(sr=SR, n_fft=N_FFT, hop=HOP, n_mels=N_MELS, power=POWER, db_ref=DB_REF,
              top_db=TOP_DB, win_frames=WIN_FRAMES)


# ------------------------------------- labels -------------------------------------------
def _read_dynamic_csv(path):
    """-> (song_ids [N], times_sec [T], values [N,T] with NaN where unannotated)."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    cols = [c for c in df.columns if c != "song_id"]
    matches = [re.fullmatch(r"sample_(\d+)ms", c) for c in cols]
    if "song_id" not in df.columns or not all(matches):
        raise ValueError(f"{path}: expected 'song_id' + 'sample_<N>ms' columns, got {list(df.columns[:5])}...")
    ids = df["song_id"].astype(int).to_numpy()
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate song_id rows")
    times = np.array([int(m.group(1)) for m in matches]) / 1000.0
    return ids, times, df[cols].to_numpy(dtype=float)


def load_dynamic_labels(dynamic_dir):
    """-> {song_id: (times_sec, valence, arousal)} keeping only timestamps where BOTH are annotated.

    Checks: same song ids, same timestamp grid, 0.5 s spacing, and that the two files are not
    accidentally identical (e.g. valence.csv copied from arousal.csv)."""
    d = Path(dynamic_dir)
    ids_a, t_a, A = _read_dynamic_csv(d / "arousal.csv")
    ids_v, t_v, V = _read_dynamic_csv(d / "valence.csv")

    if np.array_equal(A, V, equal_nan=True):
        raise ValueError("arousal.csv and valence.csv contain IDENTICAL values - one file is a copy "
                         "of the other. Re-copy the real files from the DEAM download.")
    # The two files can end at different times (the real DEAM arousal.csv has one extra final column).
    # Align on the timestamps they share; anything else can't be paired into a [valence, arousal] target.
    if not np.array_equal(t_a, t_v):
        common = np.intersect1d(t_a, t_v)
        extra_a, extra_v = np.setdiff1d(t_a, common), np.setdiff1d(t_v, common)
        n_lost = int((~np.isnan(A[:, np.isin(t_a, extra_a)])).sum() + (~np.isnan(V[:, np.isin(t_v, extra_v)])).sum())
        print(f"[note] timestamp columns differ: arousal-only {extra_a.tolist()} s, valence-only "
              f"{extra_v.tolist()} s -> using the {len(common)} shared timestamps "
              f"({n_lost} unpaired annotation value(s) dropped)")
        A, V = A[:, np.isin(t_a, common)], V[:, np.isin(t_v, common)]
        t_a = t_v = common
    step = np.unique(np.round(np.diff(t_a), 3))
    if len(step) != 1 or abs(step[0] - EXPECTED_LABEL_STEP_SEC) > 1e-6:
        raise ValueError(f"Label spacing is {step} s, expected {EXPECTED_LABEL_STEP_SEC} s")
    if set(ids_a) != set(ids_v):
        raise ValueError(f"song_id mismatch: {len(set(ids_a) - set(ids_v))} only in arousal, "
                         f"{len(set(ids_v) - set(ids_a))} only in valence")

    row_v = {int(s): i for i, s in enumerate(ids_v)}      # don't assume the two files share row order
    dyn = {}
    for i, sid in enumerate(ids_a):
        v, a = V[row_v[int(sid)]], A[i]
        ok = ~np.isnan(v) & ~np.isnan(a)
        if ok.any():
            dyn[int(sid)] = (t_a[ok], v[ok], a[ok])
    print(f"Labels: {len(dyn)} songs, {t_a[0]:.1f}s-{t_a[-1]:.1f}s grid, {step[0]} s step "
          f"({1 / step[0]:.0f} Hz)")
    return dyn


# ----------------------------------- audio / cache --------------------------------------
def index_audio(audio_dir):
    """{song_id: Path} for every <id>.mp3 under audio_dir (file stem must equal the CSV song_id)."""
    return {int(p.stem): p for p in Path(audio_dir).rglob("*.mp3") if p.stem.isdigit()}


def match_ids(audio, dyn):
    """Report and return the sorted song ids that have BOTH an mp3 and labels."""
    a, l = set(audio), set(dyn)
    common = sorted(a & l)
    print(f"IDs: {len(a)} mp3 | {len(l)} labeled | {len(common)} matched | "
          f"{len(a - l)} mp3 without labels | {len(l - a)} labels without mp3")
    if not common:
        raise RuntimeError("No song_id matches between mp3 filenames and the label CSVs")
    if l - a:
        print("  labels without mp3 (first 10):", sorted(l - a)[:10])
    return common


def cache_spectrograms(audio_paths, ids, cache_dir):
    """Decode each mp3 once -> (N_MELS, frames) float16 log-mel saved as <id>.npy (same settings as notebook)."""
    import librosa                                  # imported here so the rest of the module is light
    cache_dir.mkdir(parents=True, exist_ok=True)
    for sid in tqdm(ids, desc="log-mel"):
        out = cache_dir / f"{sid}.npy"
        if out.exists():
            continue
        try:
            y, _ = librosa.load(audio_paths[sid], sr=SR, mono=True)
        except Exception as e:                      # corrupt/unreadable file
            print(f"[skip] {sid}: {e}")
            continue
        mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                             n_mels=N_MELS, power=POWER, center=True)
        np.save(out, librosa.power_to_db(mel, ref=DB_REF, top_db=TOP_DB).astype(np.float16))


def check_label_coverage(ids, dyn, cache_dir):
    """Warn about labels that fall past the end of the audio (would indicate an id/clip mismatch)."""
    bad = []
    for sid in ids:
        f = cache_dir / f"{sid}.npy"
        if f.exists():
            dur = np.load(f, mmap_mode="r").shape[1] / FPS
            if dyn[sid][0].max() > dur + EXPECTED_LABEL_STEP_SEC:
                bad.append((sid, round(float(dyn[sid][0].max()), 1), round(dur, 1)))
    print(f"Coverage check: {len(bad)} songs have labels beyond the audio end"
          + (f" (id, last_label_s, audio_s), first 5: {bad[:5]}" if bad else " - OK"))


def make_splits(song_ids, seed=42, val_frac=0.15, test_frac=0.15):
    """Random split BY SONG so windows from one song never straddle train/val/test."""
    ids = np.array(sorted(song_ids))
    np.random.RandomState(seed).shuffle(ids)
    n_test, n_val = int(len(ids) * test_frac), int(len(ids) * val_frac)
    return {"test": ids[:n_test].tolist(),
            "val": ids[n_test:n_test + n_val].tolist(),
            "train": ids[n_test + n_val:].tolist()}


def compute_stats(train_ids, cache_dir):
    """Global mean/std of log-mel values from TRAIN songs only."""
    n, s, ss = 0, 0.0, 0.0
    for sid in tqdm(train_ids, desc="stats"):
        f = cache_dir / f"{sid}.npy"
        if f.exists():
            a = np.load(f).astype(np.float64)
            n, s, ss = n + a.size, s + a.sum(), ss + (a ** 2).sum()
    mean = s / n
    return {"mean": float(mean), "std": float(np.sqrt(ss / n - mean ** 2))}


def prepare(audio_dir, dynamic_dir, cache_dir, seed=42):
    cache_dir = Path(cache_dir)
    dyn = load_dynamic_labels(dynamic_dir)
    audio = index_audio(audio_dir)
    ids = match_ids(audio, dyn)
    cache_spectrograms(audio, ids, cache_dir)
    ids = [i for i in ids if (cache_dir / f"{i}.npy").exists()]
    check_label_coverage(ids, dyn, cache_dir)
    splits = make_splits(ids, seed=seed)
    stats = compute_stats(splits["train"], cache_dir)
    for name, obj in (("splits", splits), ("stats", stats), ("config", CONFIG)):
        json.dump(obj, open(cache_dir / f"{name}.json", "w"))
    print({k: len(v) for k, v in splits.items()}, stats)


# ----------------------------------- dataset --------------------------------------------
def build_window_index(song_ids, dyn, n_frames_of, label_stride=1):
    """One window per annotation timestamp, centered on it.
    Returns (items, n_dropped); items = [(song_id, start_frame, [valence, arousal])].
    A timestamp is dropped only if its 3 s window would run off either end of the audio."""
    half, items, dropped = WIN_FRAMES // 2, [], 0
    for sid in song_ids:
        if sid not in dyn:
            continue
        n_frames = n_frames_of(sid)
        if n_frames is None:
            continue
        t, v, a = dyn[sid]
        for k in range(0, len(t), label_stride):
            start = int(round(t[k] * FPS)) - half      # librosa(center=True): frame i is centered at i*HOP/SR s
            if start < 0 or start + WIN_FRAMES > n_frames:
                dropped += 1
                continue
            items.append((sid, start, [float(v[k]), float(a[k])]))
    return items, dropped


def spec_augment(x, max_freq=8, max_time=15):
    """One frequency mask + one time mask (zero == the mean after normalization)."""
    x = x.clone()
    f = np.random.randint(0, max_freq + 1)
    f0 = np.random.randint(0, x.shape[0] - f + 1)
    x[f0:f0 + f, :] = 0
    t = np.random.randint(0, max_time + 1)
    t0 = np.random.randint(0, x.shape[1] - t + 1)
    x[:, t0:t0 + t] = 0
    return x


class DEAMWindows(Dataset):
    """Item = (spec [1, N_MELS, WIN_FRAMES], target [2] = [valence, arousal], song_id)."""

    def __init__(self, song_ids, cache_dir, dyn, mean, std, label_stride=1, augment=False):
        self.cache_dir, self.mean, self.std, self.augment = Path(cache_dir), mean, std, augment

        def n_frames_of(sid):
            f = self.cache_dir / f"{sid}.npy"
            return np.load(f, mmap_mode="r").shape[1] if f.exists() else None

        self.items, self.dropped = build_window_index(song_ids, dyn, n_frames_of, label_stride)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        sid, s, y = self.items[i]
        spec = np.load(self.cache_dir / f"{sid}.npy", mmap_mode="r")[:, s:s + WIN_FRAMES]
        x = (torch.from_numpy(np.asarray(spec, dtype=np.float32)) - self.mean) / self.std
        if self.augment:
            x = spec_augment(x)
        return x.unsqueeze(0), torch.tensor(y, dtype=torch.float32), sid


def make_loaders(dynamic_dir, cache_dir, batch_size=64, num_workers=4, train_stride=1):
    """train_stride=2 -> every other label (1 s apart) for training; val/test always use every label."""
    cache_dir = Path(cache_dir)
    if json.load(open(cache_dir / "config.json")) != CONFIG:
        raise RuntimeError("Cache was built with different spectrogram settings; delete it and re-run prepare.")
    splits = json.load(open(cache_dir / "splits.json"))
    stats = json.load(open(cache_dir / "stats.json"))
    dyn = load_dynamic_labels(dynamic_dir)
    loaders = {}
    for name in ("train", "val", "test"):
        ds = DEAMWindows(splits[name], cache_dir, dyn, stats["mean"], stats["std"],
                         label_stride=train_stride if name == "train" else 1, augment=(name == "train"))
        loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"),
                                   num_workers=num_workers, drop_last=(name == "train"))
        print(f"{name}: {len(splits[name])} songs -> {len(ds)} windows ({ds.dropped} timestamps dropped at audio edges)")
    return loaders


def aggregate_by_song(preds, targets, song_ids):
    """Average window-level predictions/targets per song. Inputs: (N,2), (N,2), (N,)."""
    df = pd.DataFrame(np.c_[preds, targets], columns=["pv", "pa", "tv", "ta"])
    df["sid"] = np.asarray(song_ids)
    g = df.groupby("sid").mean()
    return g[["pv", "pa"]].to_numpy(), g[["tv", "ta"]].to_numpy()


# ------------------------------------- main ---------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", required=True, help="folder with <song_id>.mp3 (e.g. data/MEMD_audio)")
    ap.add_argument("--dynamic_dir", required=True,
                    help="folder holding the averaged dynamic arousal.csv and valence.csv")
    ap.add_argument("--cache_dir", default="./deam_cache")
    ap.add_argument("--skip_prepare", action="store_true", help="reuse existing cache/splits")
    args = ap.parse_args()

    if not args.skip_prepare:
        prepare(args.audio_dir, args.dynamic_dir, args.cache_dir)
    loaders = make_loaders(args.dynamic_dir, args.cache_dir, num_workers=0)
    x, y, sid = next(iter(loaders["train"]))
    print("batch x:", tuple(x.shape), "| y:", tuple(y.shape))
    print("x mean/std (should be ~0/~1):", round(x.mean().item(), 3), round(x.std().item(), 3))
    print("valence range:", y[:, 0].min().item(), y[:, 0].max().item(),
          "| arousal range:", y[:, 1].min().item(), y[:, 1].max().item())