# Synesthesia AI

**Think Ratatouille, but for music.**

In Ratatouille, Remy experiences flavors as abstract colors and shapes. Our project takes inspiration from that idea: what would it look like to represent the emotional character of music visually?

We are building a music visualizer that combines neural network emotion predictions with beat information to control animated colors, shapes, and movement.

This is our group project for **CSCI 4922: Fundamentals of Neural Networks and Deep Learning** at CU Boulder.

## Team

- Kevin Wang
- Jasmitha Gourabathini
- Suhani Agarwal

## Project Status

This is a working prototype. The full pipeline runs end to end: DEAM preprocessing, CNN training and evaluation, rhythm extraction, and a Streamlit and p5.js visualizer that animates a song from its beats and from the CNN's valence and arousal predictions.

## Our Goal

Music can change a lot within a single recording. A quiet introduction might build into an energetic chorus and then settle back down.

We want our visualizer to reflect those changes rather than assign one emotion to an entire song. Our model will estimate two values over time:

- **Valence:** how negative or positive the music's perceived emotional character is.
- **Arousal:** how calm or energetic the music feels.

These predictions represent estimated listener perceptions, rather than one objectively correct emotion for a song.


## Local Setup

Clone the repository and navigate into the project folder:

```bash
git clone <repository-url>
cd synesthesia-ai
```

Create a Python virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In VS Code, select the Python interpreter inside `.venv`.
For notebooks, select the same environment as the notebook kernel.

### Dataset Setup

Download and extract the DEAM audio and annotations into a local
`data/` folder inside the project. Keep the extracted folder structures
and filenames unchanged. Metadata is also useful; the precomputed
openSMILE features are not required for our initial exploration.

Dataset source: https://cvml.unige.ch/databases/DEAM/

The dataset and virtual environment are excluded from Git.
Each teammate needs to download the data and create their own environment.

### Initial Exploration

Our first notebook will inspect the dataset structure, match one audio
recording to its dynamic valence and arousal annotations, and visualize
the recording and labels before we begin model training.


## Pipeline
 
An audio recording is processed through two paths that share one full-track log-mel spectrogram (22,050 Hz, 64 mel bands):
 
1. **Emotion estimation:** a CNN reads a 3-second log-mel window centered on every 0.5 seconds of the track and predicts valence and arousal, each on a -1 to +1 scale.
2. **Rhythm extraction:** librosa extracts beat timing, rhythmic attacks, and loudness rises.
 
The visualizer combines the outputs. Beats and attacks create the shapes. Valence sets color, and arousal sets how energetic the scene looks (glow, size, speed, and line weight). The animation is built with p5.js and displayed through a Streamlit application. The visual mappings are design choices that have not been validated with listeners.

## Dataset
 
We use the **DEAM dataset**, which includes 1,802 music excerpts and full songs with human annotations of valence and arousal at 2 Hz (every 0.5 seconds).
 
Training uses DEAM's averaged dynamic annotations, which are already on a -1 to +1 scale and begin 15 seconds into each recording. Each training example is a 3-second log-mel window centered on one annotation timestamp, with the annotation at that time as its target. Audio before the 15-second mark is used as context but never as a target.
 
Songs are split randomly (seed 42) into 70% training, 15% validation, and 15% test, so windows from the same recording never appear in more than one split. The split is saved to `splits.json` in the cache folder. It is not grouped by artist or album. Normalization statistics (`stats.json`) are computed from the training songs only.
 
Dataset audio and generated training artifacts are kept outside Git.
 
## Modeling and Evaluation
 
The model is a small CNN (about 19,000 trainable parameters) that takes one log-mel window of shape `(1, 64, 129)` and outputs two continuous values: valence and arousal.
 
- Two blocks of 3x3 convolution, batch normalization, ReLU, and 2x2 max pooling, with 32 and then 64 filters.
- Global average pooling, dropout (0.3), and a linear `Dense(2)` output.
- An optional GRU (`--gru`) replaces global pooling. It averages over frequency only and reads the remaining time steps in order (about 44,000 parameters).
 
Training:
 
- Loss: mean squared error plus (1 - CCC), averaged over valence and arousal. The concordance correlation coefficient (CCC) measures agreement, not just correlation: it also penalizes predictions that are shifted or squashed relative to the annotations.
- Adam (learning rate 1e-3, weight decay 1e-4) with a plateau scheduler, time and frequency masking for augmentation, a validation set, and early stopping (patience 8) on validation loss. The best weights are saved to `best.pt`.
 
Evaluation on the held-out test songs is reported at the window level and at the song level (each song's window predictions averaged): RMSE, MAE, R-squared, Pearson r, and CCC for each dimension, plus accuracy-style scores (high versus low relative to the training median, and quadrant accuracy). Everything is compared with a baseline that always predicts the training mean. For any song, `python -m synesthesai.predict` plots the predicted valence and arousal timeline, and can overlay the human annotations.
 
Still to do: a linear-regression baseline on audio features, a comparison of the GRU variant with the CNN-only model, and runs with several random seeds.
 
### Results
 
The current `best.pt` on the held-out DEAM test songs (one training run, song level):
 
| | Pearson r |
|---|---|
| Arousal | 0.82 |
| Valence | 0.69 |
 
![Predicted versus human valence and arousal for the test songs](docs/images/eval_report.png)
 
Valence is harder to predict than arousal, which matches the wider music emotion recognition literature. RMSE, MAE, R-squared, and CCC for the same run are written to `eval_metrics.json` by `python -m synesthesai.evaluate`; add them here once the final model is chosen. These numbers come from a single run on a single dataset. Published results use different splits, targets, and metrics, so they should not be compared directly with other papers.
 
Known limitations:
 
- The model is trained and tested on DEAM only, mostly 45-second excerpts. It has not been evaluated on other music.
- Predictions in the first and last 1.5 seconds of a track use repeated edge frames that the model did not see in training.
- Predicted scores cluster near zero, so the visualizer applies a display-only contrast stretch (see [Valence and arousal drive color and energy](#valence-and-arousal-drive-color-and-energy)).
- The labels are averages across annotators, so the model does not capture disagreement between listeners.

## Tools

| Tool | Purpose |
|---|---|
| Python | Audio processing, training, and evaluation |
| librosa | Audio features, spectrograms, and beat extraction |
| PyTorch | CNN implementation and training (CPU inference in the app) |
| scikit-learn | Planned: linear regression baseline |
| pandas, matplotlib | Label handling, evaluation reports, and emotion plots |
| p5.js | Animated music visualization |
| Streamlit | Application interface |

## Milestones

- [x] Set up the shared repository and development environment.
- [x] Load one DEAM recording and its corresponding annotations.
- [x] Plot valence and arousal over time.
- [x] Generate a log-mel spectrogram and align audio windows with labels.
- [x] Establish song-level training, validation, and test splits.
- [ ] Implement and evaluate a linear-regression baseline.
- [x] Train and evaluate the CNN.
- [x] Build a visualizer using sample emotion values.
- [x] Connect model predictions and beat timing to the visualizer.
- [ ] Evaluate on music outside DEAM and test the color mapping with listeners.

## Potential Applications

Visual representations of music may offer additional ways to experience its rhythm and emotional qualities, including possible applications for Deaf and hard-of-hearing audiences.

Our project will explore emotion estimation and visual expression. We are not claiming accessibility benefits without evaluating the system with the intended users.

## Getting Started

After [Local Setup](#local-setup) and [Dataset Setup](#dataset-setup), run the pipeline from the repository root. `<AUDIO_DIR>` is the folder of DEAM `.mp3` files and `<DYNAMIC_DIR>` is the folder containing the averaged `arousal.csv` and `valence.csv` (put the path in quotes if it contains spaces). Decoding mp3 files needs ffmpeg or a recent `soundfile` (0.12 or later).
 
```bash
# 1. Decode audio to log-mel arrays; build song-level splits and normalization stats (one time)
python src/synethesia-ai/preprocess.py --audio_dir <AUDIO_DIR> --dynamic_dir <DYNAMIC_DIR> --cache_dir data/cache
 
# 2. Train (writes best.pt, history.csv, test_metrics.json); add --gru for the GRU variant
python src/synethesia-ai/train.py --dynamic_dir <DYNAMIC_DIR> --cache_dir data/cache
 
# 5. Run the app
python -m pip install -e '.[visualizer]'
streamlit run app.py
```
 
To use a trained model in the app, copy `best.pt` and `data/cache/stats.json` into `model/`. The two files must come from the same training run.

## Beat and rhythm extraction

The rhythm module reads the **full-song log-mel arrays** saved by
`scripts/preprocess.py` (also present at `src/synethesia-ai/preprocess.py`).
It uses the raw `data/cache/<song_id>.npy` arrays, before CNN normalization,
augmentation, or slicing into 3-second windows. No labels or model weights are
needed. Both paths share the audio clock: frame `i` is at `i * hop / sr` seconds,
starting at audio time zero, including the audio before the first DEAM label.

From the repository root, activate your environment and run:

```bash
# Lightweight rhythm-only install; the full requirements.txt also has the dependencies.
python -m pip install -e .

# Reuse a cached spectrogram and its adjacent config.json.
python -m synesthesai.rhythm data/cache/10.npy --cache --output data/10-rhythm.json

# Or create a spectrogram from an audio file and extract rhythm in one step.
python -m synesthesai.rhythm data/MEMD_audio/10.mp3 --output data/10-rhythm.json

# Tests use synthetic audio and temporary files; DEAM is not required.
python -m unittest discover -s tests -v
```

`--cache` loads `sr`, `hop`, and the mel-band count from `config.json`, so it
uses the same settings as preprocessing (currently 22050 Hz, hop 512, 64 mel
bands, centered 2048-sample STFT, power-to-dB with reference 1 and top_db 80).
Use `--config path/to/config.json` if the metadata is stored elsewhere.
For a standalone log-mel `.npy` without a config, use `--log-mel --sr 22050
--hop-length 512`. Input must be finite dB power with shape `(mel bands, frames)`,
not a spectrogram screenshot or a CNN input tensor.

Python integration:

```python
from synesthesai.rhythm import analyze_cache, extract_rhythm

rhythm = analyze_cache("data/cache/10.npy")
# Or, if the full-track log-mel array is already in memory:
# rhythm = extract_rhythm(S, sr=22050, hop_length=512)
```

The JSON-compatible result contains:

| Field | Frontend use |
| --- | --- |
| `beats` | Ordered `{time_seconds, strength}` events for the musical beat grid |
| `onsets` | Ordered `{time_seconds, strength}` events for individual rhythmic attacks |
| `tempo_bpm` | Estimated global tempo, or `null` when a beat grid cannot be established |
| `frame_times_seconds` | Audio timestamps for the frame arrays |
| `onset_strength` | Spectral-flux strengths normalized to 0–1 within this track |
| `pulse_envelope` | 0–1 pulses that rise to 1 at each beat and decay exponentially |
| `frame_interval_seconds` | Time between samples in the frame arrays |
| `pulse_decay_seconds` | Pulse decay constant; defaults to 0.12 seconds |
| `duration_seconds`, `duration_is_estimated` | Endpoint and whether it was inferred from the frame count |

The extractor uses positive spectral changes to detect attacks, then librosa's
beat tracker to estimate a tempo and beat sequence. Strength is an accent measure,
not a confidence score. Beat pulses have equal peaks; use onset strength for
additional accent-driven motion. Silence and constant spectra produce no events
and zero pulses. Clips under two seconds expose onsets without estimating tempo.

For p5.js, sample the pulse using the audio element's playback clock in `draw()`:

```javascript
// rhythm is the parsed JSON; audio is the HTMLAudioElement playing the same file.
function pulseAt(timeSeconds) {
  if (timeSeconds < 0 || timeSeconds >= rhythm.duration_seconds) return 0;
  const i = Math.floor(timeSeconds / rhythm.frame_interval_seconds);
  return rhythm.pulse_envelope[i] ?? 0;
}

function draw() {
  background(20);
  const pulse = pulseAt(audio.currentTime);
  circle(width / 2, height / 2, 80 + 60 * pulse);
}
```

Use playback time on every frame so pause, seeking, and playback-rate changes stay
synchronized. Avoid scheduling animation with a separate timer or elapsed wall
clock. Cached arrays do not store the exact audio duration: their inferred endpoint
can exceed it by up to one hop (about 23 ms with the current settings). Pass
`--duration-seconds` (or the Python `duration_seconds` argument) if the exact
source duration is known. The audio-file path supplies the exact duration itself.

Timing is limited by spectrogram resolution, and tempo estimates may choose half
or double the perceived tempo on real music. This is an offline global-tempo
tracker, not a downbeat, time-signature, or variable-tempo model. It can interpolate
beats across quiet sections. Synthetic tests verify synchronization and behavior;
DEAM recordings still need listening and visual checks for musical quality.

## Streamlit + p5.js abstract visualizer

```bash
python -m pip install -e '.[visualizer]'
streamlit run app.py
```

The page opens on **Upload**, with a visible audio drop zone for WAV, MP3, FLAC,
or OGG files (up to 20 MB and 10 minutes). Choose **Create my visualizer** to enter
**Analysis**: the full-track spectrogram is built once, then rhythm extraction and
CNN prediction run in two workers against that same read-only array. Stage cards
show actual waiting, in-progress, completed, skipped, and error states. Once the
selected analyses finish, **Playback** presents the visualizer and synchronized
audio player. Press play to start both; browsers require this user gesture.
**Try another track** returns to a fresh upload screen.

While the group's CNN integration is being finalized, the page defaults to a
clearly labeled rhythm-only preview if training normalization is unavailable.
This runs real rhythm extraction and exposes manual color controls; it does not
invent CNN scores. **Explore the original demo** also selects preview mode.
The canvas has no persistent central shape: each beat and onset gives birth to
signal-selected circles, rings, and growing swirls. Short attacks create small
circles; sustained attacks create broader rings; sustained loudness rises
(crescendos) create swirls. Objects appear at positions derived from attack
strength and spectral brightness, drift, and dissolve. An interval
without rhythmic events becomes empty once existing objects have faded.

All objects are reconstructed from audio playback time, including their age,
position, and color. Pause freezes the scene; seeking in either direction
reconstructs it immediately. Intensity, gentle motion, preview scores, and color
anchors update within the player without restarting music. Reduced-motion browser
preferences enable gentle motion by default. Fullscreen depends on browser and
embedding permissions. The rhythm strip and downloadable JSON remain available.

### Valence and arousal drive color

The visualizer accepts the CNN training pipeline's **−1 to +1** score scale.
Use **Existing valence/arousal timeline** under **Model setup & existing
predictions** on the upload screen with a list like this (timestamps are relative to the same audio):

```json
[
  {"time_seconds": 0, "valence": -0.7, "arousal": -0.5},
  {"time_seconds": 3, "valence": 0.2, "arousal": 0.8},
  {"time_seconds": 10, "valence": 0.9, "arousal": 0.4}
]
```

Timestamps must increase strictly within the recording's duration. Scores must be
finite and in range. Scores interpolate linearly between timestamps and hold the
first/last value outside that range. All visible shapes evolve together through a continuous hue spectrum. A trailing
score average softens rapid changes over the **Color transition** interval
(default 2.5 seconds, adjustable from 0.5 to 6 seconds). This deliberately delays
color changes slightly, without delaying beat events. Seeking reconstructs the
color from the score history at that playback time. The two score readouts show
the current, unsmoothed scores; the color-spectrum strip previews the range of
valence colors at the smoothed arousal level.

Four editable color anchors define the combinations of valence (V) and arousal
(A): −V/−A, −V/+A, +V/−A, and +V/+A. The initial artistic mapping is lavender,
rose, mint, and gold, respectively. Colors between the anchors interpolate hue, saturation, and lightness across
the score plane. Hue paths are unwrapped consistently to avoid sudden hue flips
or gray mixtures between contrasting anchors. These defaults are adjustable design choices, not validated
psychological color associations. Rhythm controls shape births independently of
color; changing scores does not fabricate extra beats.

Without an uploaded timeline, the preview label explicitly says **Manual preview · no
model scores**, and valence/arousal sliders let you explore the mapping with a smooth timed
transition, including while paused. With a
timeline, those sliders are disabled and reflect the interpolated scores. To use uploaded scores, turn off rhythm-only preview. A supplied timeline skips
the CNN stage and is validated against the recording duration.

### Playback and development notes

Uploads are processed in memory and converted to mono 22050 Hz PCM WAV for both
analysis and browser playback, keeping their clocks aligned. This changes fidelity
compared with the original recording. A new upload resets playback. The current analysis is retained in per-session
memory until you choose another track or restart the server. No
external audio service or CDN is required. The bundled p5.js 1.11.3 runtime and
LGPL license live in `synesthesai/web/vendor/`.

`synesthesai/visualizer.py` handles audio and timeline validation;
`web/scene.js` defines deterministic shape lifetimes and color interpolation;
`web/visualizer.js` renders the p5 canvas; `web/visualizer.html` defines the player.

```bash
python -m unittest discover -s tests -v
node --test tests/test_scene.cjs
```

### Connecting the group's CNN

`analyze_track` in `synesthesai/visualizer.py` is the frontend orchestration
boundary. A predictor receives `(log_mel, duration_seconds, stats)` and returns
a list of `{time_seconds, valence, arousal}` dictionaries. Pass a replacement as
`predictor=your_function` (or replace the default adapter in
`synesthesai/inference.py`) without changing page states, loading cards, or p5.js.
The shared array is raw, full-track log-mel power in dB: 64 mel bands, 22050 Hz,
2048 FFT, hop 512, center=True, ref=1 and top_db=80. Scores must use the training
pipeline's [-1, 1] scale and strictly increasing audio-relative timestamps.

The included optional adapter matches the current `train.py` CNN/GRU architecture
and loads `best.pt` strictly with `weights_only=True` on CPU. It predicts at 0.5 s
intervals using centered 129-frame contexts and the checkpoint's **training-set**
mean/std. Edge contexts repeat the first/last frame; linear-head outputs are
clipped to the display range. Do not compute normalization from a new upload.
Install the visualizer extra to include PyTorch. For a CPU-only install, use the
official PyTorch CPU wheel index for torch before installing the extra.

When the model is ready, supply its matching `stats.json` (`mean` and positive
`std`) through **Model setup** or place it at `model/stats.json`,
`data/cache/stats.json`, or `deam_cache/stats.json`. Set `SYNESTHESAI_CHECKPOINT`
and `SYNESTHESAI_STATS` to override server paths. Turn off rhythm-only preview to
activate inference. A checkpoint without its matching normalization is not ready
for meaningful predictions. The existing checkpoint was execution-tested using
fixture normalization only; its musical accuracy is not established here.

If emotion inference fails, the frontend retains the spectrogram metadata and
rhythm result, explains the missing requirement, and offers retry or an explicit
rhythm-only preview. Retry rebuilds the shared spectrogram and reruns analysis. It never marks failed CNN processing as completed. Model
workers do not call Streamlit; progress events are rendered on the main thread.
Audio/analysis live in per-session memory, and rerendering or downloading results
does not repeat analysis. A new track clears the previous result.

### Accessibility controls

The page uses “What does your music feel like?” and focuses on abstract shapes
and feelings. Workflow steps include a current-step marker,
section headings, a skip link, and text-based processing status announcements.

The player supports keyboard playback, visible focus rings, a skip-to-controls
link, and five-second seek steps with Left/Right (Home/End jump to the beginning
or end). Dedicated buttons skip ten seconds. Controls have larger touch targets,
readable labels, higher-contrast supporting text, and usable volume controls on
mobile. The player can scroll internally when text is enlarged.

**Pause visuals** freezes the image independently of audio; **Hide visuals**
replaces the canvas with a text notice while keeping playback controls available.
Reduced-motion preferences default to paused visuals and gentle motion, including
when the preference changes during a session. Users can explicitly re-enable
visuals. There is no autoplay.

**Text description & keyboard help** provides duration, tempo, beat/accent counts,
score-source information, and numeric valence/arousal values, so color is not the
only way to access the analysis. Playback status is announced politely; continuous
score readouts do not create live screen-reader announcements. This text describes
the analysis and controls; it is not a transcription of vocals or lyrics.

### Audio-driven shape vocabulary

Shape selection is based on measurements from the same full-track spectrogram,
not a random shape selector or an animation loop. Schema version 2 rhythm exports
add `visual_events` and `crescendos`; the original beat/onset fields remain.

| Measured event | Shape and behavior |
| --- | --- |
| Short attack, estimated duration ≤ 180 ms | Small filled circle, brief fade |
| Longer attack | Broader ring; longer sound means longer visibility (capped at 4.5 s) |
| Beat-grid position without an attack | Ring, without inventing a note duration |
| Sustained loudness rise | Swirl that unfurls and brightens during the measured build |

An attack coinciding with a beat creates one classified event instead of a
second unrelated beat shape. Relative strength sets position and size; spectral
brightness sets vertical placement (brighter sounds higher). These positions
are artistic mappings of measured features, not stereo localization or pitch.
Color still follows valence/arousal independently. Pausing, seeking, gentle
motion, and hiding visuals continue to work.

Attack duration is estimated from the local power envelope: after its peak,
a sustained 9 dB drop or the next attack ends the event. A crescendo needs a
rise of at least 6 dB across a 1.5-second window, with growth across all four
successive subintervals after smoothing. Overlapping rise windows become one
build. Swirls grow over that detected span, then release over 0.7 seconds.
A single loud hit or abrupt volume step alone does not qualify. These are
heuristics for the mixed audio; they do not identify instruments, exact note
lengths, or score-marked musical dynamics. Real recordings still need listening
checks and may need threshold tuning.

Older rhythm JSON without descriptors remains supported with basic circles and
rings. Re-extract it to enable measured attack durations and crescendo swirls.
`Text description & keyboard help` includes the same shape key.

## Troubleshooting

- **`UnicodeDecodeError: 'charmap' codec can't decode...` on Windows.** Text files must be read as UTF-8. The app reads its web files with `encoding='utf-8'`; if you add code that reads text files, pass the encoding too, or set `PYTHONUTF8=1` before running.
- **"CNN not available yet" on the upload page.** The app needs `best.pt` and a matching `stats.json` (see [Connecting the group's CNN](#connecting-the-groups-cnn)). Use the `model_paths()` command above to see where it is looking.
- **Predictions look flat or neutral.** The CNN's scores are small by nature. Raise **Color contrast** in the player, and check the raw scores in the *Valence & arousal at a glance* figure.
- **MP3 decoding fails.** Install ffmpeg, or use `soundfile` 0.12 or later.