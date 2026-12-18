# EyeTrack

**Can eye movements tell us which passage someone read? Can they tell us the words?**

EyeTrack identified the correct passage from four known texts in **297 of 360 readings (82.5%)** by readers held out of training. Predicting the words proved harder. In a separate experiment on unfamiliar passages, adding gaze to a small Transformer gave no measurable improvement over the text-only baseline.

[One-page case study](docs/EyeTrack-Case-Study.pdf) · [Experiment code and results](experiments/gaze-text/) · [Desktop user guide](USER_GUIDE.md) · [Research review](LITERATURE.md)

## Which passage did the reader see?

The first experiment used [SB-SAT](https://github.com/ahnchive/SB-SAT) eye-tracker recordings. Each of 90 eligible readers read four passages. The classifier made an independent prediction for each reading using movement angle, amplitude, speed and fixation duration. It received no text, absolute gaze coordinates or reader IDs.

| Input | Correct out of 360 | Accuracy |
| --- | ---: | ---: |
| Full sequence | 297 | **82.5%** |
| First 250 events | 184 | 51.1% |
| Same events in random order | 154 | 42.8% |
| Event count alone | 121 | 33.6% |
| Uniform random choice | 90 expected | 25.0% |

**Why order matters.** Shuffling events within each reading during training and testing reduced accuracy by 39.7 percentage points. The count stayed the same. A reader’s return to the beginning of a line, for example, can reveal formatting. The results leave open how much the classifier relied on layout.

**How the model was evaluated.** A [ridge classifier](trajectory_engine.py) combined ten groups of movement features. Five folds each held out 18 readers, keeping all four readings from each person together. The 95% reader bootstrap interval was 78.1% to 86.7%. This is an exploratory estimate for these four texts in their original layouts.

**When to withhold a prediction.** Inner folds set a cutoff on the gap between the two highest scores. The classifier answered 252 times and got 231 right, giving **91.7% accuracy at 70% coverage**. It withheld 108 readings, including 42 errors and 66 correct guesses. The four-choice model cannot reliably flag an unfamiliar document.

[Validation code](benchmark_validate.py) · [Scores and confusion matrices](experiments/gaze-text/title-validation.json) · [Refitted model](experiments/gaze-text/title-model.npz)

## Does gaze help predict unfamiliar text?

The second experiment asked a narrower question. Given the correct preceding characters, does the reader’s gaze improve prediction of the next character?

A Transformer encoder summarized each gaze sequence into eight latent vectors. A causal Transformer decoder attended to these vectors while predicting text. The experiment compared a deterministic autoencoder, a variational autoencoder (VAE) and a decoder with no gaze input.

| Decoder input | Next-character accuracy | Bits per character ↓ | After swapping gaze ↓ |
| --- | ---: | ---: | ---: |
| Text prefix alone | **24.12%** | **4.54955** | 4.54955 |
| Text prefix and deterministic gaze codes | 24.06% | 4.56624 | 4.56738 |
| Text prefix and VAE gaze codes | 23.96% | 4.55723 | 4.55757 |

The test covered **408 page readings by 19 held-out readers**. Each fold also excluded one entire passage from training. The table averages three random seeds across four passage folds, for 36 training runs. Lower bits per character means the model assigned more probability to the correct characters.

Swapping each gaze recording for a different page read by the same person changed the VAE score by only 0.00034 bits per character. The 2,046 eligible recordings cover just 22 distinct pages. This small trial leaves open whether a larger collection of different texts or a better gaze representation would change the result.

**Next experiment.** Compare sentences such as “She opened the door” and “She opened the book” with identical line breaks and letter spacing. Hold out both readers and sentence pairs. Test whether gaze changes the odds of the correct final word compared with the same prefix alone and with swapped gaze.

[Pilot methods](experiments/gaze-text/README.md) · [PyTorch implementation](experiments/gaze-text/gaze_pilot.py) · [All 36 runs](experiments/gaze-text/results.json) · [Download the pilot ZIP](docs/EyeTrack-VAE-Pilot.zip)

## Reproduce the results

Use Python 3.12 in a separate research environment. The commands below run from the repository root in PowerShell. The first check uses the saved scores and synthetic inputs. It checks the causal mask, the no-gaze control and the experiment matrix without needing a camera or the dataset.

```powershell
py -3.12 -m venv .venv-research
$python = ".\.venv-research\Scripts\python.exe"
& $python -m pip install numpy scipy torch
& $python experiments/gaze-text/check_pilot.py
```

For a full rerun, download the [pinned SB-SAT fixation file](https://github.com/ahnchive/SB-SAT/blob/39a9b09df3b0423ee527d7860db225949424cd3d/fixation/18sat_fixfinal.csv) as `18sat_fixfinal.csv` in the repository root. Both scripts check its SHA-256 digest. They write to a separate directory so the saved results stay intact.

```powershell
New-Item -ItemType Directory -Force -Path reruns
& $python benchmark_validate.py 18sat_fixfinal.csv reruns/title-validation.json reruns/title-model.npz
& $python experiments/gaze-text/gaze_pilot.py 18sat_fixfinal.csv --out reruns/results.json
```

The pilot used PyTorch 2.11.0 with CUDA, NumPy 2.5.2 and seeds 17, 29 and 43. It also runs on CPU. See the [experiment notes](experiments/gaze-text/README.md) for preprocessing, loss functions and evaluation details.

## Try the local Windows app

The desktop app supports calibration, gaze replay, blind passage tests and local storage. The benchmark scores above come from research eye trackers. Webcam performance requires separate validation.

With 64-bit Python 3.12 installed, open [Start-EyeTrack.cmd](Start-EyeTrack.cmd) to set up the desktop environment. The app opens without starting the camera. To explore without installing anything, download the [synthetic replay](Example%20-%20synthetic.html) and open it locally in a browser.

Keep personal gaze traces, video and reading transcripts private. The default local journal is unencrypted. See the [storage guide](USER_GUIDE.md#storage-replay-and-privacy) before collecting data.

[Setup and camera-free tests](USER_GUIDE.md#python-commands) · [Blind study](BLIND-STUDY.md) · [Measurement methods](METHODS.md) · [Original SB-SAT study by Ahn et al.](https://www3.cs.stonybrook.edu/~arunab/papers/etra20.pdf)
