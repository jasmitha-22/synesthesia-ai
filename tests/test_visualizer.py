"""Exercise uploaded-audio preparation and safe embedding of the real component."""
from io import BytesIO
import json
import unittest

import numpy as np
import soundfile as sf

from src.synesthesai.visualizer import demo_audio, prepare_audio, visualizer_html, validate_emotions


class VisualizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wav, cls.rhythm = prepare_audio(demo_audio())

    def test_demo_playback_matches_analysis_clock(self):
        samples, sr = sf.read(BytesIO(self.wav))
        self.assertEqual(sr, self.rhythm['sample_rate'])
        self.assertAlmostEqual(len(samples) / sr, self.rhythm['duration_seconds'])
        self.assertGreater(len(self.rhythm['beats']), 30)
        self.assertLess(abs(self.rhythm['tempo_bpm'] - 120), 5)

    def test_component_is_self_contained_and_title_cannot_close_script(self):
        title = '</script><img src=x onerror=alert(1)>'
        html = visualizer_html(self.wav, self.rhythm, title)
        self.assertNotIn(title, html)
        self.assertNotIn('__PAYLOAD__', html)
        self.assertNotIn('/* P5_LIBRARY */', html)
        self.assertNotIn('/* VISUALIZER_SCRIPT */', html)
        payload = html.split('<script id="payload" type="application/json">')[1].split('</script>')[0]
        self.assertEqual(json.loads(payload)['title'], title)
        self.assertIn('new p5(', html)
        self.assertIn('audio.currentTime', html)
        self.assertNotIn('<script src=', html)

    def test_model_timeline_validation_and_embedding(self):
        samples = [dict(time_seconds=0, valence=-1, arousal=1),
                   dict(time_seconds=12, valence=1, arousal=-1)]
        html = visualizer_html(self.wav, self.rhythm, 'demo', samples)
        payload = html.split('<script id="payload" type="application/json">')[1].split('</script>')[0]
        self.assertEqual(json.loads(payload)['emotions'], samples)
        for invalid in ([], {}, [samples[0], samples[0]], list(reversed(samples)),
                        [dict(time_seconds=0, valence=2, arousal=0)],
                        [dict(time_seconds=0, valence=float('nan'), arousal=0)],
                        [dict(time_seconds=30, valence=0, arousal=0)],
                        [dict(time_seconds=True, valence=0, arousal=0)]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_emotions(invalid, 24)

    def test_invalid_upload_and_silence(self):
        with self.assertRaises(Exception):
            prepare_audio(b'not an audio file')
        output = BytesIO()
        sf.write(output, np.zeros(22050 * 3), 22050, format='WAV')
        wav, rhythm = prepare_audio(output.getvalue())
        self.assertTrue(wav.startswith(b'RIFF'))
        self.assertEqual(rhythm['beats'], [])
        self.assertIsNone(rhythm['tempo_bpm'])
        self.assertTrue(all(p == 0 for p in rhythm['pulse_envelope']))


if __name__ == '__main__':
    unittest.main()
