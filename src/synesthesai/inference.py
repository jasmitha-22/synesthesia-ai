"""CPU inference using the architecture and normalization used by train.py."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent


def model_paths() -> tuple[Path, Path]:
    checkpoint = Path(os.environ.get('SYNESTHESAI_CHECKPOINT', ROOT / 'best.pt'))
    candidates = [ROOT / 'model/stats.json', ROOT / 'data/cache/stats.json', ROOT / 'deam_cache/stats.json']
    stats = Path(os.environ['SYNESTHESAI_STATS']) if 'SYNESTHESAI_STATS' in os.environ else next(
        (p for p in candidates if p.is_file()), candidates[0])
    return checkpoint, stats


def load_stats(data: bytes | str) -> dict:
    stats = json.loads(data)
    if not isinstance(stats, dict):
        raise ValueError('Training stats must contain mean and std.')
    for key in ('mean', 'std'):
        value = stats.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError('Training stats need finite numeric mean and std.')
    if stats['std'] <= 0:
        raise ValueError('Training standard deviation must be positive.')
    return dict(mean=stats['mean'], std=stats['std'])


def predict_emotions(log_mel: np.ndarray, duration: float, stats: dict | None = None,
                     checkpoint: Path | None = None) -> list[dict]:
    """Predict every 0.5 seconds using centered 129-frame contexts.

    Edges replicate the nearest spectrogram frame so the entire recording has
    scores. Outputs of the linear regression head are clipped to [-1, 1] only for
    the color mapping. Training mean/std must match the checkpoint; never estimate
    them from an uploaded song.
    """
    checkpoint_default, stats_path = model_paths()
    checkpoint = checkpoint or checkpoint_default
    if stats is None:
        if not stats_path.is_file():
            raise ValueError('CNN needs its training stats.json (mean and std). Add the matching file in Model setup or at model/stats.json.')
        stats = load_stats(stats_path.read_bytes())
    else:
        stats = load_stats(json.dumps(stats))
    import torch
    from torch import nn
    torch.set_num_threads(min(4, torch.get_num_threads()))

    # Matches src/synethesia-ai/train.py; strict loading rejects other architectures.
    class EmotionCNN(nn.Module):
        def __init__(self, use_gru):
            super().__init__()
            def block(cin, cout):
                return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))
            self.conv1, self.conv2 = block(1, 32), block(32, 64)
            self.use_gru = use_gru
            if use_gru:
                self.gru = nn.GRU(input_size=64, hidden_size=64, batch_first=True)
            self.drop, self.dense = nn.Dropout(.3), nn.Linear(64, 2)

        def forward(self, x):
            x = self.conv2(self.conv1(x))
            if self.use_gru:
                _, h = self.gru(x.mean(dim=2).transpose(1, 2))
                x = h[-1]
            else:
                x = x.mean(dim=(2, 3))
            return self.dense(self.drop(x))

    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = EmotionCNN(any(k.startswith('gru.') for k in state))
    model.load_state_dict(state, strict=True)
    model.eval()
    times = np.arange(0, duration, .5)
    spec = np.asarray(log_mel, dtype=np.float32)
    if spec.ndim != 2 or spec.shape[0] != 64 or not np.isfinite(spec).all():
        raise ValueError('CNN requires a finite full-track 64-band log-mel spectrogram.')
    # Match float16 cache quantization used in the training dataset.
    spec = (spec.astype(np.float16).astype(np.float32) - stats['mean']) / stats['std']
    padded = np.pad(spec, ((0, 0), (64, 64)), mode='edge')
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(times), 32):
            batch_times = times[start:start+32]
            centers = np.clip(np.rint(batch_times * 22050 / 512).astype(int), 0, spec.shape[1] - 1)
            batch = np.stack([padded[:, c:c+129] for c in centers])[:, None]
            output = model(torch.from_numpy(batch)).numpy()
            if not np.isfinite(output).all():
                raise ValueError('CNN returned non-finite scores; check the checkpoint and training stats.')
            for time, (valence, arousal) in zip(batch_times, np.clip(output, -1, 1)):
                predictions.append(dict(time_seconds=float(time), valence=float(valence), arousal=float(arousal)))
    return predictions
