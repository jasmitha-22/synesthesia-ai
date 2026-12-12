"""Synthetic audio tests: timing, cache compatibility, silence, and CLI output."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import librosa
import numpy as np
import soundfile as sf

from src.synesthesai.rhythm import analyze_audio, analyze_cache, extract_rhythm


SR = 22050
HOP = 512


def click_track(bpm=120, duration=20, sr=SR):
    times = np.arange(0.5, duration - 0.5, 60 / bpm)
    return librosa.clicks(times=times, sr=sr, length=int(duration * sr)), times


def log_mel(audio, sr=SR, hop=HOP):
    power = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=2048,
                                         hop_length=hop, n_mels=64, power=2, center=True)
    # Match the actual CNN cache including its on-disk precision.
    return librosa.power_to_db(power, ref=1.0, top_db=80).astype(np.float16)


class RhythmTests(unittest.TestCase):
    def test_regular_beats_and_frontend_envelope(self):
        for bpm in (90, 120, 150):
            with self.subTest(bpm=bpm):
                audio, expected = click_track(bpm)
                result = extract_rhythm(log_mel(audio), sr=SR, hop_length=HOP,
                                        duration_seconds=len(audio) / SR)
                self.assertLess(abs(result['tempo_bpm'] - bpm), 5)
                detected = np.array([b['time_seconds'] for b in result['beats']])
                self.assertGreater(len(detected), len(expected) * 0.8)
                # Compare against known audio attacks, not another tracker.
                errors = np.abs(detected[:, None] - expected[None, :]).min(axis=1)
                self.assertTrue(np.all(errors < 0.065), errors)
                self.assertTrue(np.all(np.diff(detected) > 0))
                envelope = np.array(result['pulse_envelope'])
                self.assertTrue(np.all((envelope >= 0) & (envelope <= 1)))
                beat_frame = round(detected[2] * SR / HOP)
                self.assertEqual(envelope[beat_frame], 1)
                self.assertLess(envelope[beat_frame + 1], 1)
                self.assertEqual(len(envelope), len(result['frame_times_seconds']))
                self.assertLess(result['frame_times_seconds'][-1], 20)
                self.assertFalse(result['duration_is_estimated'])
                json.dumps(result, allow_nan=False)

    def test_silence_constant_and_short_input(self):
        for mel in (log_mel(np.zeros(SR * 3)), np.full((64, 300), -20),
                    np.zeros((64, 1)), np.zeros((64, 2))):
            with self.subTest(shape=mel.shape):
                result = extract_rhythm(mel, sr=SR, hop_length=HOP)
                self.assertIsNone(result['tempo_bpm'])
                self.assertEqual(result['beats'], [])
                self.assertEqual(result['onsets'], [])
                self.assertTrue(np.all(np.array(result['pulse_envelope']) == 0))

    def test_alternate_sample_rate_and_hop(self):
        sr, hop = 16000, 256
        audio, expected = click_track(sr=sr)
        result = extract_rhythm(log_mel(audio, sr, hop), sr=sr, hop_length=hop)
        detected = np.array([b['time_seconds'] for b in result['beats']])
        self.assertGreater(len(detected), 25)
        self.assertLess(np.abs(detected[:, None] - expected).min(axis=1).max(), .065)

    def test_onsets_in_short_clip_without_tempo(self):
        audio = librosa.clicks(times=[.25, .7, 1.2], sr=SR, length=int(SR * 1.5))
        result = extract_rhythm(log_mel(audio), sr=SR, hop_length=HOP)
        self.assertGreaterEqual(len(result['onsets']), 2)
        self.assertEqual(result['beats'], [])
        self.assertIsNone(result['tempo_bpm'])

    def test_short_and_sustained_attacks_have_distinct_visual_descriptors(self):
        audio = np.zeros(SR * 5)
        for start, duration in ((.5, .05), (2, .7)):
            t = np.arange(int(SR * duration)) / SR
            audio[int(start * SR):int(start * SR) + len(t)] = .4 * np.sin(2 * np.pi * 440 * t)
        result = extract_rhythm(log_mel(audio), sr=SR, hop_length=HOP)
        attacks = [e for e in result['visual_events'] if e['type'].endswith('_attack')]
        short = min(attacks, key=lambda e: abs(e['time_seconds'] - .5))
        sustained = min(attacks, key=lambda e: abs(e['time_seconds'] - 2))
        self.assertEqual(short['type'], 'short_attack')
        self.assertLess(short['duration_seconds'], .18)
        self.assertEqual(sustained['type'], 'sustained_attack')
        self.assertGreater(sustained['duration_seconds'], .5)
        self.assertTrue(all(0 <= e['brightness'] <= 1 for e in result['visual_events']))

    def test_crescendo_requires_sustained_growth_not_a_volume_step(self):
        t = np.arange(SR * 8) / SR
        carrier = np.sin(2 * np.pi * 440 * t)
        for name, db in [('ramp', -30 + 6 * np.clip(t - 2, 0, 4)),
                         ('step', np.where(t < 3, -30, -6)),
                         ('fall', -6 - 6 * np.clip(t - 2, 0, 4))]:
            result = extract_rhythm(log_mel(carrier * 10 ** (db / 20)), sr=SR, hop_length=HOP)
            with self.subTest(name=name):
                if name == 'ramp':
                    self.assertEqual(len(result['crescendos']), 1)
                    event = result['crescendos'][0]
                    self.assertGreater(event['duration_seconds'], 2)
                    self.assertGreater(event['gain_db'], 6)
                    self.assertGreater(event['time_seconds'], 1)
                    self.assertLess(event['time_seconds'], 3)
                else:
                    self.assertEqual(result['crescendos'], [])
            json.dumps(result, allow_nan=False)

    def test_bad_input(self):
        for mel in (np.zeros(10), np.zeros((64, 0)), np.zeros((1, 10)),
                    np.full((64, 10), np.nan), np.full((64, 10), np.inf)):
            with self.assertRaises(ValueError):
                extract_rhythm(mel, sr=SR, hop_length=HOP)
        for kwargs in ({'sr': 0}, {'hop_length': -1}, {'hop_length': 1.5},
                       {'duration_seconds': 999}, {'pulse_decay_seconds': 0},
                       {'start_bpm': float('nan')}):
            options = dict(sr=SR, hop_length=HOP)
            options.update(kwargs)
            with self.assertRaises(ValueError):
                extract_rhythm(np.zeros((64, 100)), **options)

    def test_cache_and_audio_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio, _ = click_track(duration=8)
            sf.write(root / 'song.wav', audio, SR, subtype='FLOAT')
            np.save(root / '10.npy', log_mel(audio))
            config = dict(sr=SR, n_fft=2048, hop=HOP, n_mels=64, power=2.0,
                          db_ref=1.0, top_db=80.0, win_frames=129)
            (root / 'config.json').write_text(json.dumps(config))
            cached = analyze_cache(root / '10.npy')
            direct = analyze_audio(root / 'song.wav')
            self.assertGreater(len(cached['beats']), 8)
            np.testing.assert_allclose([b['time_seconds'] for b in cached['beats']],
                                       [b['time_seconds'] for b in direct['beats']], atol=HOP / SR)
            for args in ([str(root / '10.npy'), '--cache'], [str(root / 'song.wav')],
                         [str(root / '10.npy'), '--log-mel', '--sr', str(SR)]):
                subprocess.run([sys.executable, '-m', 'synesthesai.rhythm', *args,
                                '--output', str(root / 'rhythm.json')], check=True, capture_output=True)
                result = json.loads((root / 'rhythm.json').read_text())
                self.assertGreater(len(result['beats']), 8)
            config['n_mels'] = 128
            (root / 'config.json').write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                analyze_cache(root / '10.npy')


if __name__ == '__main__':
    unittest.main()
