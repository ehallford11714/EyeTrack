# EyeTrack study guide

## What the score means

The app asks a **closed-set identification** question. Given one reader's earlier examples and a new series of gaze positions, which known passage best matches the series? The text of each candidate is supplied by the library. The query contains only times and calibrated positions, with missing points where tracking failed. The target ID, keypresses, ratings, images and trial order stay outside scoring. The display code retains the answer for evaluation. A CSV prediction has no answer key.

No measured gaze path uniquely specifies a text. Replacing a sentence with another that has the same layout can leave the observed movement nearly unchanged. The letter task tests an additional hypothesis about isolated responses. A separate model handles natural reading because those responses and the return-to-dot task differ.

### Time, directions and movement

- A nine-dot affine calibration precedes each block. At least six validation and two end-check dots are needed. The new experiment rejects median radial errors above 180 and 210 virtual pixels respectively. These are coarse pilot gates for comparing trajectories. They do not certify single-letter resolution. Use the [original position test](RESEARCH.md) to check that separately.
- In the letter task the eyes begin at (300, 360). The letter appears at (900, 360) for 950 ms. The dot returns for 800 ms. Every letter has the same geometry. A complete round presents the alphabet in shuffled order. A missing trial can be retried in another round. The task's fixed timing can encourage anticipation.
- The movement detector estimates each leg from the last sample below 20% of displacement to the first sustained sample above 80%. The latency estimate references the beginning of this sampled interval relative to the software display update. The average speed proxy divides the full anchor distance by the sampled interval. This can overstate or understate speed. Large gaps, unresolved transitions and very brief fixations are rejected.
- Angle is measured counterclockwise from the right in the 1200 × 720 virtual stimulus. A movement to the left is near ±180°. Templates average angles circularly. Distances are virtual pixels. A recorded speed in pixels/s cannot be compared directly with laboratory degrees/s.
- The 13 signature features include latency, movement span, angle, amplitude, mean speed, time until the return starts, observed target dwell, within-fixation dispersion, return latency, return movement span, return angle, return speed and endpoint error. Trial-to-trial variation is summarized by median absolute deviation. The classifier compares robust scaled differences against per-letter centers and includes spectral distance. It withholds calls with weak separation or a large distance.
- A nominal 30 fps stream samples approximately every 33,333 µs. Software event times use a monotonic clock and are expressed in microseconds. The display, camera and keyboard each introduce unknown latency. The reported inference time measures the classifier call, excluding capture, signal preparation, database reads and rendering. [Bridges et al.](https://pubmed.ncbi.nlm.nih.gov/33005482/) measured timing under specific hardware and software setups. EyeTrack has not undergone that external validation.

### Sparse encoder and decoder

The encoder linearly resamples valid coordinates onto a 30 Hz grid, takes first differences in pixels/s, and applies a 16-point Hamming-window short-time Fourier transform with a four-sample hop. Short gaps are interpolated for the spectrum. Resampling cannot recover high-frequency motion absent from the camera stream. Time is shown horizontally. The two vertical bands cover 0–15 Hz for horizontal and vertical velocity. Each window covers about 533 ms and adjacent windows are about 133 ms apart.

The compressed sparse row matrix has one row per window and 18 columns. The first nine store horizontal frequency bins and the remaining nine store vertical bins. Each axis retains DC and its two strongest other bins. Entries are complex real/imaginary pairs. The app stores the first and last coordinates and timing metadata with the matrix. The decoder restores omitted coefficients as zero, applies the inverse transform, combines overlapping windows, integrates velocity and corrects endpoint drift. Reconstruction RMSE compares the reconstructed trace with the resampled trace. It measures compression loss, not gaze accuracy or reading accuracy. Spectral similarity uses a fixed-length normalized log-magnitude envelope.

### One-seed reconstruction check

Seed 1 generates one three-second path across two known lines at 240 Hz. The encoder receives 91 positions at 30 Hz. The evaluator reserves the other 630 positions. A unit test changes hidden positions while keeping the matrix fixed and checks that every decoded path stays identical. No model is trained on the simulation.

The refined inverse alternates between the stored complex coefficients and a consistent overlapping velocity signal for 48 iterations. It enforces zero padding and known endpoints. Shape-preserving piecewise cubic interpolation then estimates intermediate coordinates on each axis. At scoring time all paths use straight lines between output points. Errors are radial root mean squared distances in virtual pixels at identical withheld times.

| Output | Points | Withheld error |
|---|---:|---:|
| Original inverse, 30 Hz | 91 | 48.58 px |
| Refined inverse, 30 Hz | 91 | 29.79 px |
| Refined and cubic, 60 Hz | 181 | 28.04 px |
| Refined and cubic, 120 Hz | 361 | 27.76 px |
| Refined and cubic, 240 Hz | 721 | 27.71 px |

Most of this example's improvement comes from refinement. Interpolation changes the drawn path. It adds no independent timing evidence. The example aligns letters on the refined native grid. The real trial classifier and timing features use the original measurements. These results describe one constructed path and cannot establish human reading accuracy.

### Facial movement during trials

The optional branch uses [facial landmark estimation](https://arxiv.org/abs/1907.06724) and [refined eye and lip regions](https://arxiv.org/abs/2006.10962). EyeTrack computes roll in the image plane plus nose shifts, eyebrow heights, eyelid openings, mouth width, lip separation and corner lift. Distances use an eye-aligned coordinate system and the outer eye-corner span as scale. Nose shifts are approximate image displacements. Perspective, glasses, head motion and tracking errors can affect the estimates. No electrical muscle activity is measured. [Barrett et al., 2019](https://pubmed.ncbi.nlm.nih.gov/31313636/) describe variability in the interpretation of facial movements. Keep mood a self-report.

Calibration needs 24 usable settled frames. A trial needs 18 usable frames and 70% coverage. Each channel uses the larger of a minimum threshold and 2.5 times the calibration median absolute deviation scaled by 1.4826. A visible change requires an absolute median shift or half the 90th–10th percentile range above that threshold, with at least 15% of frames beyond 70% of the threshold. The saved summary contains offsets, ranges, thresholds and a masked feature vector. Frame images and landmark coordinates are discarded.

The primary score always uses gaze. For an accepted gaze call with discernible facial movement and at least two face summaries per candidate, the exploratory comparison weights normalized gaze distance at 85% and facial distance at 15%. The facial distance compares the masked vector with each candidate's median training vector. A close combined score can abstain. These defaults have no clinical or experimental validation. The Storage table compares only eligible paired tests, which can select easier trials. To assess added value, report eligibility and abstention rates, balance layouts, hold out whole sessions and compare both methods on the same preregistered trials.

### Ranking and possible letter sequences

Passage trials last six seconds. The program records a 36-point median-smoothed path and groups stable samples spanning at least 90 ms inside a fixed 135 × 130 pixel range. The screen-space thresholds are independent of the target text. Long gaps break the sequence. Jump descriptors summarize angle, amplitude and speed. Speed divides the distance between successive stable positions by the interval between them. It is not peak velocity.

The classifier uses constrained dynamic time warping on position and displacement, plus spectral and jump histogram distances. It averages the nearest two examples per candidate. A Viterbi decoder considers the three nearest plausible printed positions and an unmatched state at each fixation. Local argmax chooses each landing independently. Joint argmax maximizes the total observation and transition score, with backpointers recovering the sequence. The transition term uses forward and return preferences and agreement with observed direction, distance and speed. The result is exact within this pruned set of states. A second pass computes the best competing full path through each alternative position. A weak margin or a position near the edge of the cell leaves a dot in the mask. This preserves regressions in time order and shows evidence in reading order separately.

Every trained candidate receives the same scoring procedure. A mean negative best-path score, floored at zero, contributes a layout penalty with weight 0.025. The three closest candidates show alternate sequences and partial masks. A score is a relative distance and cannot be interpreted as a probability. An unknown decision leaves those paths as conditional hypotheses.

These weights and thresholds are engineering defaults, not fitted physiological constants. Similarity can identify layout, memorized reading habits or line count. For a strong test use similar layouts, new recordings and repeated sessions.

## From a velocity spectrum to a 3D model

[Harwood, Mezey and Harris](https://pubmed.ncbi.nlm.nih.gov/10516327/) studied Fourier spectra of horizontal saccades in ten participants. Their evidence supports studying movement shape in frequency space. It provides no evidence that a sparse webcam spectrum uniquely identifies letters or objects. [Short-time Fourier analysis](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html) permits inversion with compatible analysis and synthesis windows. Here the heat map is a visualization. Inversion uses the underlying complex coefficients, scale and endpoint information. Dropping coefficients loses information.

### Three interpretations of depth

1. **Time or speed.** The app decodes a two-dimensional gaze trace. Elapsed time or the logarithm of reconstructed speed provides the third plotting axis. Time as a third axis has a precedent in [space–time gaze visualization](https://eyetracking.upol.cz/Data/ETB_Popelka.pdf). A circular cross section around the curve produces a mesh. The radius is an artistic parameter.
2. **Spectral surface.** One axis represents the time window, a second represents frequency, and surface height represents log spectral magnitude across the two velocity channels. This is a chart in 3D. Unlike the time and speed views, it does not invert phase to plot positions.
3. **Paired views.** The editor supplies two synchronized orthographic paths, front (X,Y) and side (Z,Y), in known units and with known point correspondence. Both are independently encoded and decoded. The resulting path combines front X, mean Y and side Z. The common height and correspondence are explicit constraints. [Research into multiview CAD reconstruction](https://sam.ensam.eu/handle/10985/26191) uses matching projections with richer constraints. Our simplified construction creates a swept path rather than solving general object reconstruction. Moving between targets uses a synthetic smooth polynomial with a shared timing schedule.

For a single front view, replacing every Z coordinate with its reflection leaves X and Y unchanged. Consequently both shapes produce the same front matrix. The test suite checks this counterexample. Measuring physical depth would require additional observations. [Wang et al.](https://xiwang1212.github.io/homepage/project_saliency/gaze_tracking.html) used a known object model and markers. [Hirzle et al.](https://thirzle.github.io/pdf/uist2018_humandepthsensor_hirzle.pdf) studied binocular vergence with a headset and external tracking. EyeTrack's face-camera features average the eyes, and no such depth signal is available.

### Synthetic reconstruction check

The following values come from the 22-point editor preset at 240 ms requested dwell, sampled on the 30 Hz grid. The reference is the designed center path, before adding the tube. These results are in arbitrary design units and are independent of recognition accuracy. Retention counts nonzero front entries out of 1,152 possible complex coefficients. JSON size also includes metadata.

| Bins kept per axis | Front nonzeros | Front position RMSE | Paired 3D RMSE |
|---|---:|---:|---:|
| 1 | 120 | 100.19 | 123.60 |
| 2 | 240 | 22.00 | 32.24 |
| 3 | 360 | 13.90 | 20.28 |
| 5 | 600 | 2.36 | 3.44 |
| 7 | 840 | 0.34 | 0.50 |
| 9 | 1,068 | <0.01 | <0.01 |

Exported OBJ meshes have arbitrary units and may intersect themselves where a curve folds. No check for a watertight or printable solid is performed. The paired-view test concerns numerical reconstruction of specified geometry. It does not test imaging accuracy or physical object recovery.

## Research anchors

| Evidence | What it supports here |
|---|---|
| [Bahill, Clark & Stark, 1975](https://doi.org/10.1016/0025-5564(75)90075-9) studied the relationship of saccade size, duration and peak velocity. | Record amplitude and movement time together. Expect correlated measurements. |
| [Matsuzaki et al., 2000](https://pubmed.ncbi.nlm.nih.gov/10793544/) reported median latencies of 180 ms in a gap task, 216 ms in a simultaneous task and 240 ms in an overlap task with nine adults. | Cue timing changes the observed result. These figures are study context, not individual thresholds. |
| [Lai et al., 2020](https://pubmed.ncbi.nlm.nih.gov/31056528/) reported precision better than 10 ms for mean latency after roughly 65 measurements in their validated smartphone setup. [Leube & Rifai, 2017](https://pubmed.ncbi.nlm.nih.gov/33828659/) found more saccades at 120 Hz than at 60 Hz. | Prefer repeated trials and independent camera validation. Two examples unlock a pilot. They do not establish precise latency or a reliable letter signature. |
| [Rayner, 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2906818/) reviewed ordinary reading, including typical fixation durations around 200–250 ms and movement lengths of 7–9 letter spaces. | Letter skips are expected. Fixating one location can support perception of multiple letters. The fixed dot task differs from ordinary reading. |
| [Russell & Barrett, 1999](https://pubmed.ncbi.nlm.nih.gov/10353204/) discuss pleasantness and activation as dimensions of affect. [A controlled sleep-loss study](https://pubmed.ncbi.nlm.nih.gov/16268380/) found task-dependent effects on saccadic latency. | Ask for optional pleasantness and activation ratings separately. Avoid inferring mood, sleep deprivation or any diagnosis from a gaze trace. The two 1–5 ratings are informal self-reports. |
| [Doran, Van Dongen & Dinges, 2001](https://pubmed.ncbi.nlm.nih.gov/11330205/) studied changes in reaction time variability under prolonged sleep loss. [Decision-model research](https://pmc.ncbi.nlm.nih.gov/articles/PMC7575468/) examines joint response-time and accuracy analysis. | Display variability, errors and omissions alongside speed. The six-letter keyboard check is a recognition task with a motor response. It is not a validated vigilance test or an isolated perceptual threshold. |

## Reading the dashboard

The latest state comparison uses up to ten earlier sessions in the same task, with at least three eligible sessions. Median eye latency and its spread require eight usable movements and frame periods within 25% of the latest block. Key timing and its spread need four or more correct responses. Compare keyboard accuracy on equal-sized blocks. Reaction times include the display, decision and hand movement. Practice, fatigue, lighting, different glasses and camera drift can all change a result.

For the strongest unsupported-claim check, compare blind top-choice accuracy with random selection among eligible classes. The A–Z baseline is 1/26, about 3.85%. The passage baseline depends on how many passages were learned at each trial. Rejected signals, uncertain calls and correct accepted predictions are separate counts. A high score from just one or two trials is weak evidence. Identical stored signals are rejected, but re-encoding or cropping a training trace can evade this check. Always collect independent tests.

Before claiming a real effect, define the analysis in advance, balance directions and stimulus timing in a separate replication, vary passages independently of their line layouts, and hold out entire readers or sessions. Compare to a shuffled-label baseline and a layout-only model. Compare timing and coordinates to a synchronized research-grade eye tracker. There is currently no human validation of this prototype's letter or passage accuracy.
