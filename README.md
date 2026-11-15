# Synesthesia AI

**Think Ratatouille, but for music.**

In Ratatouille, Rémy experiences flavors as abstract colors and shapes. Our project takes inspiration from that idea: what would it look like to represent the emotional character of music visually?

We are building a music visualizer that combines neural network emotion predictions with beat information to control animated colors, shapes, and movement.

This is our group project for **CSCI 4922: Fundamentals of Neural Networks and Deep Learning** at CU Boulder.

## Team

- Kevin Wang
- Jasmitha Gourabathini
- Suhani Agarwal

## Project Status

This project is in early development. The pipeline below describes our planned implementation. Training results and instructions for running the application will be added as we build and test it.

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


## Planned Pipeline

We will process an audio recording through two paths:

1. **Emotion estimation:** Convert the audio into log-mel spectrogram windows and use a CNN to predict valence and arousal over time.
2. **Rhythm extraction:** Use librosa to extract beat timing and rhythmic information.

The visualizer will combine the outputs. Beat timing will drive rhythmic pulses, while predicted valence and arousal will influence properties such as color and movement.

We plan to build the animation with p5.js and display it through a Streamlit application. The exact visual mappings are still being explored.

## Dataset

We plan to use the **DEAM dataset**, which includes music recordings and human annotations of valence and arousal over time.

Our first preprocessing tasks are to inspect the annotation format, align labels with audio windows, and choose a window length and stride.

We will split the data by song before generating training and evaluation windows so that windows from the same recording do not appear across those splits.

Dataset audio and generated training artifacts will be kept outside Git. Instructions for obtaining and organizing the data will be added during setup.

## Modeling and Evaluation

Our initial neural network will be a CNN that takes a log-mel spectrogram window as input and outputs two continuous predictions: valence and arousal.

We plan to:

- Train with mean squared error (MSE) loss.
- Use a validation set and early stopping.
- Evaluate predictions using MSE and concordance correlation coefficient (CCC).
- Compare the CNN against a linear regression baseline using audio features.
- Plot predicted and annotated emotion timelines to inspect how well the model follows changes within songs.

If time permits, we will explore a GRU or LSTM extension to model relationships between consecutive audio windows.

## Planned Tools

| Tool | Purpose |
|---|---|
| Python | Audio processing, training, and evaluation |
| librosa | Audio features, spectrograms, and beat extraction |
| Neural network framework, to be selected | CNN implementation and training |
| scikit-learn | Linear regression baseline and supporting utilities |
| p5.js | Animated music visualization |
| Streamlit | Application interface |

## Initial Milestones

- [ ] Set up the shared repository and development environment.
- [ ] Load one DEAM recording and its corresponding annotations.
- [ ] Plot valence and arousal over time.
- [ ] Generate a log-mel spectrogram and align audio windows with labels.
- [ ] Establish song-level training, validation, and test splits.
- [ ] Implement and evaluate a simple baseline.
- [ ] Train and evaluate the CNN.
- [ ] Build a visualizer using sample emotion values.
- [ ] Connect model predictions and beat timing to the visualizer.

## Potential Applications

Visual representations of music may offer additional ways to experience its rhythm and emotional qualities, including possible applications for Deaf and hard-of-hearing audiences.

Our project will explore emotion estimation and visual expression. We are not claiming accessibility benefits without evaluating the system with the intended users.

## Getting Started

Setup and execution instructions will be added once we have selected our neural network framework and established the first working pipeline.

The repository currently documents our project plan; a runnable application is not yet available.
