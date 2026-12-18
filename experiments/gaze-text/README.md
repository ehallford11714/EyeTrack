# Does gaze improve next-character prediction?

This small EyeTrack experiment compares a Transformer with a text-only input, a deterministic gaze autoencoder and a variational gaze autoencoder (VAE). The accompanying case study also covers a separate four-passage classification experiment.

## Findings

The VAE did not improve average next-character prediction over text alone in this pilot. Substituting a different page's gaze from the same reader changed its score by only 0.00034 bits per character. The model may have learned little from the gaze or discarded useful information during compression. These results cannot distinguish those explanations.

| Inputs | Bits per character | After swapping gaze | Top-1 character accuracy |
| --- | ---: | ---: | ---: |
| Prior characters only | 4.54955 | 4.54955 | 24.12% |
| Prior characters and deterministic gaze codes | 4.56624 | 4.56738 | 24.06% |
| Prior characters and variational gaze codes | 4.55723 | 4.55757 | 23.96% |

Lower bits per character is better. Each model gets the true preceding characters at every step. The scores pool character predictions across 408 eligible page readings from 19 held-out readers and average over three initializations. Every run used the same test readers. No run got every character of a test page and its end marker right. This check uses the equivalence between matching every next token on the true prefix and matching the entire greedy sequence. There was no free-running word-error evaluation.

## Run locally

Use Python 3.12, NumPy and PyTorch. The recorded run used NumPy 2.5.2 and PyTorch 2.11.0+cu128 on CUDA. The script falls back to CPU. Results may vary slightly by device and library version. No pretrained weights are required.

1. Obtain the original [SB-SAT fixation CSV](https://github.com/ahnchive/SB-SAT/blob/39a9b09df3b0423ee527d7860db225949424cd3d/fixation/18sat_fixfinal.csv) from the [dataset authors](https://www3.cs.stonybrook.edu/~arunab/papers/etra20.pdf). Keep the original bytes for the SHA-256 check. The dataset is separate from this archive.
2. Use the following commands in this directory. The first command checks causal masking, the no-gaze control and the recorded result matrix. The second trains a fresh set of models and writes a separate output file.

```sh
python check_pilot.py
python gaze_pilot.py 18sat_fixfinal.csv --out rerun.json
```

The JSON contains aggregate scores. No participant identifiers, gaze records, text samples or weights are included.

## Experiment design

- The page experiment starts with 95 readers and 22 distinct page transcripts across four documents. It keeps 2,046 page readings with at least four usable movements. A transcript comes from the ordered printed word areas pooled across readers. Only the target uses those labels. Text is lowercased and restricted to English letters and spaces.
- A fixed random split reserves 19 readers (seed 17). Each of four folds also withholds one complete document, including every page from that document, from training. Only the reserved readers on the withheld document count toward test results. Page readings are repeated measures, and three seeds do not triple the sample size.
- The gaze input uses angle represented by sine and cosine, log amplitude, log speed and the log of one plus the preceding fixation duration. Each page is interpolated to 64 steps and scaled using training data. This drops explicit length and absolute position, but layout and timing can still influence features.
- A Transformer encoder pools each group of eight steps and supplies eight 12-dimensional codes. A linear layer reconstructs the gaze features. The VAE samples during training and uses posterior means at test time. It adds a KL penalty that increases to 0.01 over three epochs. Both gaze models use a reconstruction weight of 0.1. The text-only control provides fixed zeros to the same memory projection.
- The causal Transformer decoder has one layer, width 64 and four heads. All models train from scratch with AdamW at 0.002 for six epochs, using seeds 17, 29 and 43. The model receives a start token and a shifted prefix. Padding and the end marker are excluded from character metrics. For the swap control, replace the gaze with the next available page for the same reader and document, wrapping at the end. Each test uses a single rotation.
- The event-count control is separate. It assigns one of four familiar titles using the closest training-set median number of eligible events. It uses the original EyeTrack eligibility criteria and five reader folds. It classified 121 of 360 readings correctly. The full four-title model is maintained in EyeTrack. The file title-validation.json holds its rerun results, including confusion matrices, intervals and coverage. This pilot script only retrains the character models and runs the event-count control.

## Next experiment

Collect new pairs of sentences with the same word lengths and line breaks, varying one target word at a time. Randomize presentation and hold out both people and sentence pairs. Compare the change in the two candidate words' log odds after adding gaze to the same text context. Include a same-reader gaze swap. Report the paired differences by reader and sentence pair. The existing four documents cannot resolve how well this transfers to unfamiliar text or webcams.
