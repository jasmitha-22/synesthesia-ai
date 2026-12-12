"""Frontend integration contract and real parallel-stage orchestration."""
from io import BytesIO
from pathlib import Path
from threading import Barrier
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from src.synesthesai.visualizer import analyze_track
from src.synesthesai.inference import load_stats, predict_emotions


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        output = BytesIO()
        sf.write(output, np.zeros(22050 * 2), 22050, format='WAV')
        cls.audio = output.getvalue()

    def test_shared_spectrogram_reaches_both_workers_concurrently(self):
        barrier, inputs, updates = Barrier(2), [], []
        def rhythm(mel, **kwargs):
            inputs.append(mel)
            barrier.wait(timeout=10)
            return dict(beats=[], duration_seconds=2)
        def predictor(mel, duration, stats):
            inputs.append(mel)
            barrier.wait(timeout=10)
            return [dict(time_seconds=0, valence=.5, arousal=-.2)]
        with patch('synesthesai.visualizer.extract_rhythm', side_effect=rhythm):
            result = analyze_track(self.audio, predictor=predictor,
                                   progress=lambda *args: updates.append(args))
        self.assertIs(inputs[0], inputs[1])
        self.assertFalse(inputs[0].flags.writeable)
        self.assertEqual(result['emotions'][0]['valence'], .5)
        self.assertIsNone(result['emotion_error'])
        self.assertEqual({stage for stage, state, _ in updates if state == 'done'},
                         {'spectrogram', 'emotion', 'rhythm'})

    def test_preview_skips_cnn_and_model_failure_preserves_rhythm(self):
        def fail(*args):
            raise ValueError('Model not available yet')
        preview = analyze_track(self.audio, preview_only=True, predictor=fail)
        self.assertIsNone(preview['emotion_error'])
        self.assertIsNone(preview['emotions'])
        blocked = analyze_track(self.audio, predictor=fail)
        self.assertEqual(blocked['emotion_error'], 'Model not available yet')
        self.assertIn('rhythm', blocked)
        invalid = analyze_track(self.audio, predictor=lambda *args: [dict(time_seconds=0, valence=7, arousal=0)])
        self.assertIn('[-1, 1]', invalid['emotion_error'])

    def test_uploaded_scores_and_invalid_stats(self):
        emotions = [dict(time_seconds=0, valence=.1, arousal=.3)]
        result = analyze_track(self.audio, emotions=emotions)
        self.assertEqual(result['emotion_source'], 'uploaded')
        self.assertEqual(result['emotions'], emotions)
        for data in ('{}', '{"mean":0,"std":0}', '{"mean":true,"std":1}'):
            with self.assertRaises(ValueError):
                load_stats(data)

    def test_decode_and_uploaded_timeline_errors_report_the_actual_stage(self):
        updates = []
        with self.assertRaises(Exception):
            analyze_track(b'not audio', progress=lambda *args: updates.append(args))
        self.assertEqual(updates[-1][0:2], ('spectrogram', 'error'))
        updates.clear()
        result = analyze_track(self.audio, emotions=[dict(time_seconds=4, valence=0, arousal=0)],
                               progress=lambda *args: updates.append(args))
        self.assertIsNotNone(result['emotion_error'])
        self.assertIn('rhythm', result)
        self.assertTrue(any(stage == 'emotion' and status == 'error' for stage, status, _ in updates))

    def test_existing_checkpoint_executes_with_test_normalization_only(self):
        # Fixture statistics test execution/compatibility, not real prediction quality.
        checkpoint = Path(__file__).resolve().parent.parent / 'best.pt'
        mel = np.full((64, 87), -20, dtype=np.float32)
        scores = predict_emotions(mel, 2, stats={'mean': -20, 'std': 10}, checkpoint=checkpoint)
        self.assertEqual([s['time_seconds'] for s in scores], [0, .5, 1, 1.5])
        self.assertTrue(all(-1 <= s['valence'] <= 1 and -1 <= s['arousal'] <= 1 for s in scores))


if __name__ == '__main__':
    unittest.main()
