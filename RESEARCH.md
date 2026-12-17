# Can a face webcam resolve individual letters?

**Test the position first.** A calibrated camera can sometimes distinguish large, widely spaced targets on a stationary display. An eye movement by itself does not identify a character. Two passages with the same layout could produce the same measured movements. Even a precise gaze point is not a direct measure of recognition, attention or comprehension.

## What the evidence supports

| Question | Evidence and consequence for this prototype |
|---|---|
| Does a reader visit every letter? | Average forward movements in alphabetic reading often span about 7–9 character spaces. English readers take in useful information on either side of fixation, especially to the right. A sequence of landing positions will omit letters, revisit words and occasionally land between them. [Rayner, Eye Movements in Reading: Models and Data](https://pmc.ncbi.nlm.nih.gov/articles/PMC2906818/) |
| Can a common webcam time a saccade? | At 30 frames/s the gap between samples is about 33 ms. A typical forward reading saccade may last only 20–35 ms. A mobile-tracker comparison found better saccade detection and duration estimates at 120 Hz than at 60 Hz. Use a validated, higher-rate tracker for trajectories, onset or peak velocity. [Rayner et al., So Much to Read, So Little Time](https://journals.sagepub.com/doi/10.1177/1529100615623267) and [Leube & Rifai, reading task comparison](https://pubmed.ncbi.nlm.nih.gov/33828659/) |
| Can a webcam localize a single character? | One separately engineered webcam system reported 1.4° overall accuracy. At 60 cm, 60 × tan(1.4°) is about 1.47 cm. At a hypothetical 3 mm character pitch that spans almost five cells. This illustrates the scale of the challenge. Reading Lab must measure its own errors on each session. [Webcam eye tracking close to laboratory standards](https://pubmed.ncbi.nlm.nih.gov/37821751/) |
| Is a low sampling rate ever useful? | Experiments with downsampled high-quality data show some aggregate reading effects remain measurable with enough observations. Those findings concern group-level effects and cannot validate an individual webcam fixation. [How low can you go?](https://pmc.ncbi.nlm.nih.gov/articles/PMC12149270/) |
| Do iris landmarks provide screen gaze? | MediaPipe localizes the eye and iris. A screen mapping still needs calibration. The pinned Face Mesh implementation refines eye landmarks locally. [MediaPipe Iris](https://chuoling.github.io/mediapipe/solutions/iris.html) and [Face Mesh](https://chuoling.github.io/mediapipe/solutions/face_mesh.html) |

## How the reading model works

1. OpenCV decodes webcam or file frames. The webcam buffer keeps the newest frame. Timestamps measure when frames arrived at the app. Camera buffering and display latency remain unmeasured. Lost frames cannot be reconstructed.
2. In each eye, project the iris center onto the line joining the corners and its perpendicular. Divide by eye width and average the two eyes. Reject small eyes, apparent closures, inconsistent landmarks and substantial face movement. This simple guard cannot correct all head rotations, reflections or eyelid effects.
3. Fit a two-dimensional affine transform from the median features of each calibration dot to the stimulus. Leave eight additional dots out of the fit. Measure horizontal and vertical errors separately in character widths and line heights. Each validation, cue and drift target uses its last 350 ms. These short target medians can still be easier than free reading.
4. Group stable samples with a variant of [Salvucci and Goldberg's dispersion method](https://doi.org/10.1145/355017.355028). A fixation needs at least three points spanning 100 ms and a range at most 0.78 of a cell along each axis. Missing points or gaps over 80 ms split runs. Durations are sample spans. The displacement between successive fixations is a proxy for a possible saccade. The gap between them includes sampling uncertainty.
5. Each printed position is a possible hidden state. Its observation likelihood falls with distance from the median fixation center. Estimated noise combines dot errors, within-fixation median absolute deviations and a minimum spread. A transition matrix favors forward steps, nearby refixations, some regressions and returns from line ends. It also allows unexpected moves. The filtered state is proportional to the spatial likelihood times the predicted prior raised to the power 0.35. A missing interval, off-text observation far from the grid or gap over 160 ms resets the prior. Compare with `--prior 0` on the same saved trace.
6. This is a small, hand-weighted behavioral model. It omits lexical processing, attention dynamics and comprehension. Full reading models such as [E-Z Reader](https://pmc.ncbi.nlm.nih.gov/articles/PMC3374660/) address richer mechanisms. Regressions have multiple possible causes, as discussed in [the Information Gathering Framework](https://pmc.ncbi.nlm.nih.gov/articles/PMC7888242/). A backward movement alone cannot establish confusion.

## What counts as sufficient for this MVP

The following cutoffs are conservative **engineering choices for a pilot**, without clinical or population validation.

| Check | Default criterion |
|---|---|
| Calibration | At least 7 usable dots out of 9 and a nondegenerate two-dimensional fit |
| Validation | At least 6 distinct usable dots. The 90th percentile of absolute X and Y error must each be below half a cell on its axis. |
| Prompted accuracy | At least 80% correct across at least 10 prompts. The supplied test uses 12, so 10 hits are needed. At least 6 distinct positions, or every position on a smaller grid. |
| Drift | All 3 end targets within half a cell on both axes |
| Reading signal | At least 20 processed frames/s, 75% usable frames and 90% of the reading interval spanned |
| Individual landing | The predicted position must remain in the cell after allowing for each axis's validation error, with a normalized model score of at least 0.70. The score is a relative weight among printed cells, not a calibrated probability of correctness. |

For the default passage a cell is 126 × 168 virtual pixels. A horizontal validation error of 75 pixels already exceeds the 63-pixel half-width. As a first design estimate choose a pitch greater than twice each axis's measured error, then repeat validation. The app caps horizontal pitch at 140. Mere enlargement cannot fix drifting calibration.

**If a session fails**, the app withholds all letter labels. Coordinates and movement counts from poor measurements can also be unreliable. An unsolvable calibration produces only raw diagnostic files. Inspect `targets.csv` to see whether failures cluster at one edge, and `samples.csv` for head movement or signal loss.

## What was verified

| Test | Observed result |
|---|---|
| Synthetic moving pupil encoded and decoded with OpenCV at 30 fps | 12/12 cued positions, all 9 programmed landing positions recovered, 2 missing reading frames rejected |
| Same fixture with a 115-pixel horizontal shift after calibration | 0/12 cued positions, all 9 letter estimates withheld |
| Face landmark smoke test | Both eyes detected on 16 repeated frames of Matplotlib's sample portrait. A blank frame yielded no face. |
| Guided test with mock camera | Tk stimulus sequence, local recording and frame timing verified without a physical camera |

The optical fixture tests software with a deliberately simple mapping. Its ground-truth sequence is used only for scoring. The face test checks detection. **Human reading accuracy on the user's webcam remains unknown.**

## Next validation experiment

1. Collect consented sessions across several readers and at least two days. Vary passages, cue order, target spacing and lighting. Keep each reader's calibration separate. Reserve entire readers and sessions for final evaluation.
2. Prespecify the acceptable error, coverage and failure rate for the intended use. Include failed sessions. Report per-reader prompted hit rate, missing trials, median and 90th-percentile spatial error, tracked fraction and repeatability. Twelve prompts give a rough screen with considerable sampling uncertainty.
3. For free reading, synchronize a validated reference eye tracker with the displayed text and webcam. Compare matched fixation times and positions, missed and extra events, exact-cell and within-one-cell accuracy, and abstention coverage. Count position IDs separately even when the same letter repeats.
4. Compare spatial-only and reading-order models on identical data, including regressions and line changes. Keep the prior only if it improves held-out performance at comparable coverage. A prompted hit rate cannot substitute for this comparison.
5. To study letter recognition itself, add separate behavioral responses such as forced-choice probes under a controlled display protocol. Evaluate those responses separately from landing positions.
