"""Describe attacks and sustained loudness rises in full-track log-mel power.

These are transparent signal heuristics, not instrument or musical-form labels.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d


def describe_events(mel, onset_frames, beat_frames, strengths, frame_seconds, duration):
    # Relative power avoids overflow and is invariant to the spectrogram dB reference.
    power = np.power(10.0, (mel - np.max(mel)) / 10.0)
    energy = power.mean(axis=0)
    level = 10 * np.log10(np.maximum(energy, 1e-12))
    brightness = (power * np.linspace(0, 1, mel.shape[0])[:, None]).sum(axis=0) / np.maximum(power.sum(axis=0), 1e-12)
    events = []
    for index, frame in enumerate(onset_frames):
        limit = int(onset_frames[index + 1]) if index + 1 < len(onset_frames) else mel.shape[1]
        # The centered STFT may report the attack just before its energy peak.
        peak_end = min(limit, frame + max(2, int(.08 / frame_seconds)))
        peak = frame + int(np.argmax(level[frame:peak_end]))
        threshold = level[peak] - 9  # sustained fall in power marks the release
        end = limit
        for candidate in range(peak + 1, limit - 1):
            if np.all(level[candidate:candidate + 2] < threshold):
                end = candidate
                break
        length = min(duration - frame * frame_seconds, (end - frame) * frame_seconds)
        length = max(frame_seconds, length)
        events.append(dict(time_seconds=float(frame * frame_seconds), duration_seconds=float(length),
                           strength=float(strengths[frame]), brightness=float(brightness[peak]),
                           type='short_attack' if length <= .18 else 'sustained_attack',
                           on_beat=bool(np.any(np.abs(beat_frames - frame) * frame_seconds <= .08))))

    # Keep grid beats with no detected attack, but never fabricate note duration.
    for frame in beat_frames:
        if np.any(np.abs(onset_frames - frame) * frame_seconds <= .08):
            continue
        if level[frame] < level.max() - 45:
            continue
        events.append(dict(time_seconds=float(frame * frame_seconds), duration_seconds=0.0,
                           strength=float(strengths[frame]), brightness=float(brightness[frame]),
                           type='beat', on_beat=True))

    # A crescendo requires a sustained rise across several subintervals. An
    # isolated hit or sudden volume step does not qualify, even with a large gain.
    smooth = uniform_filter1d(level, size=max(1, round(.2 / frame_seconds)), mode='nearest')
    window = max(5, round(1.5 / frame_seconds))
    stride = max(1, round(.1 / frame_seconds))
    candidates = []
    for end in range(window, len(level), stride):
        start = end - window
        edges = np.linspace(start, end + 1, 6, dtype=int)
        sections = np.array([np.median(smooth[a:b]) for a, b in zip(edges[:-1], edges[1:])])
        gain = float(sections[-1] - sections[0])
        if gain >= 6 and np.all(np.diff(sections) >= .7) and sections[0] > level.max() - 45:
            candidates.append((start, end))
    spans = []
    for start, end in candidates:
        if spans and start <= spans[-1][1]:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    crescendos = []
    for start, end in spans:
        length = min(duration, end * frame_seconds) - start * frame_seconds
        gain = float(smooth[end] - smooth[start])
        event = dict(time_seconds=float(start * frame_seconds), duration_seconds=float(length),
                     strength=float(np.clip(gain / 18, 0, 1)), gain_db=gain,
                     brightness=float(np.mean(brightness[start:end + 1])), type='crescendo', on_beat=False)
        crescendos.append(event)
        events.append(event)
    return sorted(events, key=lambda event: event['time_seconds']), crescendos
