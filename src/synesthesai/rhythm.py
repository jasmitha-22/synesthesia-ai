"""Extract frontend pulse timing from a full-track log-mel spectrogram.

Spectrograms have shape (mel bands, time frames), contain power in decibels,
and use centered STFT windows. Frame t corresponds to t * hop_length / sr.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np

from src.synesthesai.rhythm_features import describe_events


def extract_rhythm(
    log_mel: np.ndarray,
    *,
    sr: int,
    hop_length: int,
    duration_seconds: float | None = None,
    pulse_decay_seconds: float = 0.12,
    start_bpm: float = 120.0,
) -> dict:
    """Return JSON-compatible beat events, onsets, and a frame-based pulse envelope.

    Supply the sample rate and hop length used to create log_mel, even if the
    source recording had a different sample rate. Do not pass an image, linear
    mel power, MFCCs, or independently normalized spectrogram windows. The whole
    track must share one dB reference. Beat tracking estimates a steady global
    tempo; onsets retain rhythmic accents that do not fall on that beat grid.
    """
    mel = np.asarray(log_mel, dtype=float)
    if mel.ndim != 2 or mel.shape[0] < 2 or mel.shape[1] < 1:
        raise ValueError("log_mel must have shape (at least 2 mel bands, at least 1 frame)")
    if not np.isfinite(mel).all():
        raise ValueError("log_mel must contain only finite dB values")
    for name, value in (("sr", sr), ("hop_length", hop_length)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("pulse_decay_seconds", pulse_decay_seconds), ("start_bpm", start_bpm)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    frame_seconds = hop_length / sr
    frame_times = np.arange(mel.shape[1]) * frame_seconds
    duration = mel.shape[1] * frame_seconds if duration_seconds is None else float(duration_seconds)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration_seconds must be positive and finite")
    # Centered STFTs may include a final frame exactly at the audio endpoint.
    if duration < frame_times[-1] - 1e-9 or duration > mel.shape[1] * frame_seconds + 1e-9:
        raise ValueError("duration_seconds must agree with the spectrogram frame count")

    # Positive spectral flux: mean aggregation preserves narrow-band percussion.
    # S already uses the input frame clock; do not add an STFT centering offset.
    if mel.shape[1] < 3:
        onset = np.zeros(mel.shape[1])
    else:
        onset = librosa.onset.onset_strength(S=mel, sr=sr, hop_length=hop_length,
                                            center=False, aggregate=np.mean)
    peak = float(onset.max())
    normalized = onset / peak if peak > 1e-8 else np.zeros_like(onset)
    beat_frames = np.array([], dtype=int)
    onset_frames = np.array([], dtype=int)
    tempo_bpm = None
    # Short clips still expose onset events; they cannot establish a beat grid.
    if peak > 1e-8:
        onset_frames = librosa.onset.onset_detect(onset_envelope=normalized, sr=sr,
                                                 hop_length=hop_length, backtrack=False)
        if duration >= 2.0 and len(onset_frames) >= 3:
            tempo, beat_frames = librosa.beat.beat_track(
                onset_envelope=normalized, sr=sr, hop_length=hop_length,
                start_bpm=start_bpm, trim=True,
            )
            if len(beat_frames):
                tempo_bpm = float(np.asarray(tempo).reshape(-1)[0])
    beat_frames = beat_frames[frame_times[beat_frames] < duration]
    onset_frames = onset_frames[frame_times[onset_frames] < duration]
    if not len(beat_frames):
        tempo_bpm = None
    beat_times = frame_times[beat_frames]
    pulse = np.zeros_like(frame_times)
    if len(beat_times):
        previous = np.searchsorted(beat_times, frame_times, side="right") - 1
        active = previous >= 0
        pulse[active] = np.exp(-(frame_times[active] - beat_times[previous[active]]) / pulse_decay_seconds)
    valid = frame_times < duration
    visual_events, crescendos = describe_events(mel, onset_frames, beat_frames, normalized,
                                               frame_seconds, duration)
    return {
        "schema_version": 2,
        "duration_seconds": duration,
        "duration_is_estimated": duration_seconds is None,
        "sample_rate": int(sr),
        "hop_length": int(hop_length),
        "frame_interval_seconds": frame_seconds,
        "tempo_bpm": tempo_bpm,
        "pulse_decay_seconds": float(pulse_decay_seconds),
        "beats": [{"time_seconds": float(frame_times[i]), "strength": float(normalized[i])}
                  for i in beat_frames],
        "onsets": [{"time_seconds": float(frame_times[i]), "strength": float(normalized[i])}
                   for i in onset_frames],
        "frame_times_seconds": frame_times[valid].tolist(),
        "onset_strength": normalized[valid].tolist(),
        "pulse_envelope": pulse[valid].tolist(),
        "visual_events": visual_events,
        "crescendos": crescendos,
        "max_visual_lifetime_seconds": max([4.5] + [e['duration_seconds'] + .7 for e in crescendos]),
    }


def analyze_cache(path: str | Path, *, config_path: str | Path | None = None,
                  duration_seconds: float | None = None) -> dict:
    """Read an unnormalized full-song .npy and the preprocessing config.json.

    Compatible with scripts/preprocess.py and src/synethesia-ai/preprocess.py.
    No PyTorch, labels, stats.json, or CNN weights are needed.
    """
    path = Path(path)
    config_path = Path(config_path) if config_path is not None else path.parent / "config.json"
    config = json.loads(config_path.read_text())
    required = {"sr", "hop", "n_mels", "power", "db_ref", "top_db"}
    if not isinstance(config, dict) or not required.issubset(config):
        raise ValueError("cache config must contain sr, hop, n_mels, power, db_ref, top_db")
    if config["power"] != 2.0 or config["db_ref"] != 1.0 or config["top_db"] != 80.0:
        raise ValueError("expected preprocessing cache with power=2, db_ref=1, top_db=80")
    mel = np.load(path, allow_pickle=False)
    if mel.ndim != 2 or mel.shape[0] != config["n_mels"]:
        raise ValueError("cache mel-band count does not match config.json")
    return extract_rhythm(mel, sr=config["sr"], hop_length=config["hop"],
                          duration_seconds=duration_seconds)


def analyze_audio(path: str | Path, *, hop_length: int = 512) -> dict:
    """Load a recording as mono using the CNN preprocessing settings and analyze its log-mel power."""
    audio, sr = librosa.load(path, sr=22050, mono=True)
    if not len(audio):
        raise ValueError("audio file is empty")
    power = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=2048,
                                           hop_length=hop_length, n_mels=64, power=2.0, center=True)
    log_mel = librosa.power_to_db(power, ref=1.0, top_db=80.0)
    return extract_rhythm(log_mel, sr=sr, hop_length=hop_length,
                          duration_seconds=len(audio) / sr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Audio file, or .npy dB log-mel array with --log-mel")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON file")
    parser.add_argument("--cache", action="store_true", help="Read a CNN .npy cache and adjacent config.json")
    parser.add_argument("--config", type=Path, help="Override config.json path with --cache")
    parser.add_argument("--log-mel", action="store_true", help="Read a (mel bands, frames) NumPy array")
    parser.add_argument("--sr", type=int, help="Spectrogram sample rate; required with --log-mel")
    parser.add_argument("--hop-length", type=int, help="Audio/raw-array hop length (default 512); cache uses config.json")
    parser.add_argument("--duration-seconds", type=float, help="Exact audio duration for --log-mel or --cache")
    args = parser.parse_args()
    if args.cache and args.log_mel:
        parser.error("choose either --cache or --log-mel")
    if args.config is not None and not args.cache:
        parser.error("--config requires --cache")
    if args.cache and (args.sr is not None or args.hop_length is not None):
        parser.error("--cache reads sr and hop from config.json; omit --sr and --hop-length")
    if args.log_mel and args.sr is None:
        parser.error("--sr is required with --log-mel")
    if not (args.log_mel or args.cache) and (args.sr is not None or args.duration_seconds is not None):
        parser.error("--sr requires --log-mel; --duration-seconds requires --log-mel or --cache")
    if args.hop_length is not None and args.hop_length <= 0:
        parser.error("--hop-length must be positive")
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    try:
        if args.cache:
            result = analyze_cache(args.input, config_path=args.config,
                                   duration_seconds=args.duration_seconds)
        elif args.log_mel:
            result = extract_rhythm(np.load(args.input, allow_pickle=False), sr=args.sr,
                                    hop_length=args.hop_length or 512, duration_seconds=args.duration_seconds)
        else:
            result = analyze_audio(args.input, hop_length=args.hop_length or 512)
        args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Rhythm extraction failed: {exc}\n")


if __name__ == "__main__":
    main()
