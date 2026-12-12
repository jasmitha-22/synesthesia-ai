"""Audio preparation and a self-contained Streamlit/p5.js component."""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.synesthesai.rhythm import extract_rhythm

MAX_AUDIO_SECONDS = 600
WEB = Path(__file__).parent / 'web'


def make_spectrogram(data: bytes) -> tuple[bytes, np.ndarray, float]:
    """Build one full-track log-mel array shared by rhythm and CNN workers."""
    audio, sr = librosa.load(BytesIO(data), sr=22050, mono=True, duration=MAX_AUDIO_SECONDS + 1)
    if not len(audio):
        raise ValueError('This file contains no audio samples.')
    if len(audio) / sr > MAX_AUDIO_SECONDS:
        raise ValueError('Please choose a track of 10 minutes or less.')
    if not np.isfinite(audio).all():
        raise ValueError('This file contains invalid audio samples.')
    audio = np.clip(audio, -1, 1)
    power = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=2048,
                                         hop_length=512, n_mels=64, center=True)
    mel = librosa.power_to_db(power, ref=1.0, top_db=80)
    output = BytesIO()
    sf.write(output, audio, sr, format='WAV', subtype='PCM_16')
    return output.getvalue(), mel, len(audio) / sr


def prepare_audio(data: bytes) -> tuple[bytes, dict]:
    """Compatibility helper for the rhythm-only API."""
    wav, mel, duration = make_spectrogram(data)
    return wav, extract_rhythm(mel, sr=22050, hop_length=512, duration_seconds=duration)


def analyze_track(data: bytes, *, stats: dict | None = None, emotions: list | None = None,
                  preview_only: bool = False, progress=None, predictor=None) -> dict:
    """Report real stage transitions; run CNN and rhythm concurrently after mel.

    Only the calling thread invokes progress, keeping Streamlit out of workers.
    CNN failure is recoverable but explicit; decode/rhythm failures propagate.
    """
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    from src.synesthesai.inference import predict_emotions

    report = progress or (lambda stage, state, detail: None)
    report('spectrogram', 'running', 'Decoding audio and building the full-track log-mel spectrogram')
    try:
        wav, mel, duration = make_spectrogram(data)
    except Exception as exc:
        report('spectrogram', 'error', str(exc))
        raise
    mel.setflags(write=False)
    report('spectrogram', 'done', f'64 mel bands · {mel.shape[1]:,} frames · {duration:.1f} seconds')
    result = dict(audio=wav, emotions=None, emotion_error=None, duration=duration, mel = mel,
                  mel_shape=mel.shape, emotion_source='preview' if preview_only else 'cnn')
    report('rhythm', 'running', 'Finding beats and rhythmic accents')
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(extract_rhythm, mel, sr=22050, hop_length=512,
                               duration_seconds=duration): 'rhythm'}
        if preview_only:
            report('emotion', 'skipped', 'Manual color preview · CNN not run')
        elif emotions is not None:
            try:
                result['emotions'] = validate_emotions(emotions, duration)
            except ValueError as exc:
                result['emotion_error'] = str(exc)
                report('emotion', 'error', str(exc))
            else:
                result['emotion_source'] = 'uploaded'
                report('emotion', 'done', 'Using your uploaded score timeline')
        else:
            report('emotion', 'running', 'CNN predicting valence and arousal from the same spectrogram')
            pending[pool.submit(predictor or predict_emotions, mel, duration, stats)] = 'emotion'
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                stage = pending.pop(future)
                try:
                    value = future.result()
                    if stage == 'emotion':
                        value = validate_emotions(value, duration)
                except Exception as exc:
                    report(stage, 'error', str(exc))
                    if stage == 'rhythm':
                        raise
                    result['emotion_error'] = str(exc)
                else:
                    result['rhythm' if stage == 'rhythm' else 'emotions'] = value
                    report(stage, 'done', f'{len(value["beats"])} beats found' if stage == 'rhythm'
                           else f'{len(value)} valence/arousal predictions ready')
    return result


def demo_audio() -> bytes:
    """Generate a small original instrumental loop; no external media needed."""
    sr, duration = 22050, 24
    audio = np.zeros(sr * duration)
    rng = np.random.default_rng(12)
    chords = [(220, 261.63, 329.63), (174.61, 220, 261.63),
              (130.81, 164.81, 196), (196, 246.94, 293.66)]
    for beat in range(48):
        start = int(beat * .5 * sr)
        length = min(int(.48 * sr), len(audio) - start)
        t = np.arange(length) / sr
        chord = chords[(beat // 12) % 4]
        # Soft mallet arpeggio over a warm pad, bass drum and brushed percussion.
        note = chord[beat % 3] * (2 if beat % 4 else 1)
        sound = .16 * np.sin(2 * np.pi * note * t) * np.exp(-t * 10)
        sound += .06 * sum(np.sin(2 * np.pi * f * t) for f in chord) * np.sin(np.pi * t / .48) ** 2
        sound += .22 * np.sin(2 * np.pi * (48 * t + 3 * (1 - np.exp(-t * 30)))) * np.exp(-t * 20)
        sound += .035 * rng.normal(size=length) * np.exp(-t * 75)
        audio[start:start + length] += sound
        if beat % 2:
            audio[start:start + length] += .06 * rng.normal(size=length) * np.exp(-t * 30)
    audio[:sr // 40] *= np.linspace(0, 1, sr // 40)
    audio[-(sr // 4):] *= np.linspace(1, 0, sr // 4)
    output = BytesIO()
    sf.write(output, audio, sr, format='WAV', subtype='PCM_16')
    return output.getvalue()


def validate_emotions(samples: list, duration_seconds: float) -> list[dict]:
    """Validate time-aligned CNN scores on the training pipeline's [-1, 1] scale."""
    if not isinstance(samples, list) or not samples or len(samples) > 100_000:
        raise ValueError('Emotion data must be a nonempty list of at most 100000 samples.')
    result = []
    previous = -1.0
    for sample in samples:
        if not isinstance(sample, dict) or not {'time_seconds', 'valence', 'arousal'} <= sample.keys():
            raise ValueError('Each sample needs time_seconds, valence, and arousal.')
        values = [sample[key] for key in ('time_seconds', 'valence', 'arousal')]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) for v in values):
            raise ValueError('Emotion timestamps and scores must be finite numbers.')
        time, valence, arousal = values
        if time <= previous or not 0 <= time <= duration_seconds:
            raise ValueError('Emotion timestamps must increase strictly within the audio duration.')
        if not (-1 <= valence <= 1 and -1 <= arousal <= 1):
            raise ValueError('Valence and arousal must be in [-1, 1].')
        result.append(dict(time_seconds=time, valence=valence, arousal=arousal))
        previous = time
    return result


def visualizer_html(audio: bytes, rhythm: dict, title: str, emotions: list | None = None) -> str:
    """Embed local p5, audio, and safely serialized data in one iframe document."""
    payload = json.dumps({
        'audio': base64.b64encode(audio).decode('ascii'),
        'rhythm': rhythm, 'title': title,
        'emotions': validate_emotions(emotions, rhythm['duration_seconds']) if emotions is not None else [],
    }, allow_nan=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    template = (WEB / 'visualizer.html').read_text()
    return template.replace('/* P5_LIBRARY */', (WEB / 'vendor' / 'p5.min.js').read_text()).replace(
        '/* SCENE_SCRIPT */', (WEB / 'scene.js').read_text()).replace(
        '/* VISUALIZER_SCRIPT */', (WEB / 'visualizer.js').read_text()).replace('__PAYLOAD__', payload)
