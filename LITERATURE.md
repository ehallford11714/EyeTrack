# What can eye movements tell us about the text being read?

*EyeTrack research review • 17 December 2026 • Development results*

**A complete recording often identifies a familiar document. The evidence for spelling out unfamiliar text is weak.** In our four-choice experiment, a model using relative movements and pauses identified 297 of 360 readings. It made 63 errors when required to choose every time. We would need 27 more correct decisions on the same sample to reach 90% at full coverage.

| Measure | Result | Count |
|---|---|---|
| All readings | 82.5% | 297 of 360 correct |
| Accepted readings | 91.7% | 231 of 252 correct |
| Coverage | 70.0% | 108 of 360 withheld |

When allowed to pass, the model identified 231 of 252 readings it accepted. Of the other 108, its first guess would have been right 66 times and wrong 42 times. The rule discarded two thirds of all errors at the cost of withholding many correct guesses.

## Three questions with different answers

| Question | Best evidence here | Interpretation |
|---|---|---|
| Which of four known documents? | 82.5% across all 360 readings. Chance is 25%. | Useful evidence of identity under the original formatting. |
| Which letter begins a visited word? | Mean recall 5.77% over 24 initials. Uniform chance is 4.17%. | Weak proxy. The corpus has word labels, with no isolated letter trials. |
| What did the unseen page say? | 0 exact pages in 2,046 attempts. Word error rate 102.1%. | The decoder cannot reliably recover the wording. |

**The practical decision.** Offer a four-document research classifier with a visible option to withhold a result. Keep the unknown-text experiment and personal webcam comparisons separately scored. A confident choice from a small library cannot establish that a genuinely new text belongs to that library.

The percentages above come from EyeTrack analyses of the [SB-SAT dataset](https://github.com/ahnchive/SB-SAT). The original investigators studied reading comprehension. They did not report these classifier results. No human webcam accuracy follows from this dataset.

---

# How reading produces movement

*01 / Scientific foundations*

## The reader samples several letters at once

In skilled English reading, fixations commonly last about 200–250 ms and forward movements span roughly 7–9 character positions. Useful information extends unevenly around fixation. The span varies with script, difficulty and skill. [Rayner’s review](https://pmc.ncbi.nlm.nih.gov/articles/PMC2906818/) connects these observations to models of eye guidance. [Schotter, Angele and Rayner](https://pubmed.ncbi.nlm.nih.gov/22042596/) review experiments that change text while the eyes move and show that previews influence subsequent processing.

A reader may process part of a word before looking directly at it, skip it altogether or look back more than once. Consequently, the number of jumps gives no one-to-one index into a letter sequence. The line “a cat sat” and the line “a dog ran” have identical word lengths. On a monospaced display, identical jumps would leave the middle words unresolved. Language can favor one completion even when the sensor evidence is identical.

## Two models explain why context could help

[Reichle and colleagues’ E-Z Reader](https://pubmed.ncbi.nlm.nih.gov/9450374/) links lexical processing to the preparation of an eye movement and the shift of attention. It motivates looking at a pause together with the next jump. [Engbert and colleagues’ SWIFT](https://pubmed.ncbi.nlm.nih.gov/16262468/) permits spatially distributed word processing and models competition among potential targets. It motivates retaining alternative interpretations over neighboring events.

The distinction matters for inference. Under either account the processing of one word can affect behavior associated with another. The same fixation pattern can result from different words. EyeTrack borrows these predictions about context. It does not implement a fitted version of either cognitive model.

## From association to identification

[Analyses of the Dundee corpus](https://pubmed.ncbi.nlm.nih.gov/22643118/) examine how word frequency and predictability relate to inspection times. [Experiments on predictability and initial fixations](https://pubmed.ncbi.nlm.nih.gov/11248279/) found little influence on the initial landing location. Even when averaging thousands of trials reveals a difference between common and uncommon words, their individual response distributions can substantially overlap.

**Testable prediction.** Hold word length, font, starting location, sentence context and reader constant. If identity contributes useful information, a classifier should distinguish new examples above a matched language baseline. The current four-document score cannot answer that question.

---

# What a backward jump means

*02 / Regressions, timing and sequence*

## Three movements that can look similar

[Inhoff, Kim and Radach’s review of regressions](https://pmc.ncbi.nlm.nih.gov/articles/PMC6802794/) distinguishes short corrections that can support word recognition from longer movements that can help revise an interpretation. [The Information Gathering Framework](https://pmc.ncbi.nlm.nih.gov/articles/PMC7888242/) treats a return to earlier material as a way to acquire more evidence. Distance alone does not uniquely separate the mechanisms.

In left-to-right multiline text a long leftward movement often starts a new line. The gaze may fall short and make another corrective movement. [Work on undersweep fixations](https://pmc.ncbi.nlm.nih.gov/articles/PMC6863793/) shows why the time between these movements deserves separate treatment. A pattern that resembles retracing may reveal where lines break. That could make the layout recognizable even with no evidence of the words themselves.

| Observed pattern | Plausible explanation | Field and control |
|---|---|---|
| Short leftward step, then forward | Correction, refixation or rereading | Compare local pairs with the same steps shuffled. |
| Long leftward and slightly downward | Return to next line | Measure signed X and Y jointly. Retest after changing line width. |
| Long pause after a return | Additional processing, orientation or tracking loss | Condition on preceding and following movements. Exclude dropouts. |
| Repeated large vertical excursions | Review, page transitions or calibration drift | Remove the excursions. Repeat with reading order counterbalanced. |

## Why speed and spectrum need controls

The [saccadic main sequence](https://doi.org/10.1016/0025-5564(75)90075-9) relates amplitude to movement dynamics. [Harwood and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC6782780/) show how the Fourier spectrum describes a well-sampled saccade. Amplitude, duration, speed and spectral energy overlap. Counting all four as independent observations overstates the evidence.

EyeTrack uses recorded **mean** angular speed in the research model. Dividing amplitude by mean speed estimates movement duration. It cannot recover acceleration or peak speed. The suggested next feature is the deviation of log speed from a training-only curve fitted to log amplitude, stratified by direction. A gain after this adjustment would support an effect beyond jump size.

---

# What the camera can measure

*03 / Sampling, optics and physiological interpretation*

## Time resolution sets the limit

At 30 frames per second consecutive samples are about 33.3 ms apart. A short movement can occur entirely between frames. A microsecond timestamp describes when software observed a frame. Exposure, delivery, refresh and display delays remain. [Leube and Rifai](https://pubmed.ncbi.nlm.nih.gov/33828659/) found advantages for 120 Hz over 60 Hz during reading. [A downsampling study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12149270/) found that some aggregate effects survive lower rates, with changes to fixation detection. Those findings are compatible because detecting one short movement and estimating a population average are different tasks.

[Kaduk and colleagues](https://pubmed.ncbi.nlm.nih.gov/37821751/) reported about 1.4° accuracy for a separately engineered webcam system. At 60 cm that angle spans about 15 mm, nearly five hypothetical 3 mm character cells. Each EyeTrack setup needs its own validation. Upsampling to 120 Hz makes a smoother reconstruction. It adds no sensor observations.

## Corneal reflections and apparent pupil size

A small reflection on the cornea can serve as a reference for the center of the pupil. [Wyatt](https://pmc.ncbi.nlm.nih.gov/articles/PMC2948855/) shows why changes in pupil diameter can shift apparent gaze. EyeTrack usually has an iris landmark and a candidate highlight. A separate pupil estimate requires a resolved dark ellipse. Both offsets can change with pose, glasses, focus, lighting or multiple reflections. A visible bright spot does not identify its reflecting surface with certainty.

[Dual Purkinje image tracking](https://pmc.ncbi.nlm.nih.gov/articles/PMC10166114/) measures reflections from different eye surfaces with specialized optics. [Quantitative photorefraction](https://pubmed.ncbi.nlm.nih.gov/3223511/) relies on controlled illumination geometry and calibration. A passive RGB webcam cannot supply a validated refractive error, lens shape or depth measurement from these offsets. EyeTrack reports relative changes only.

## Perception, mood and facial movement

[Pupillometry research](https://pubmed.ncbi.nlm.nih.gov/31517190/) identifies light, viewing distance and arousal as competing influences. [A review of facial expression inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC6640856/) documents variation with context. [Visually guided reaction-time experiments](https://pubmed.ncbi.nlm.nih.gov/10793544/) show that cue timing itself shifts latency. Use a recognition response with accuracy and an optional self-rating to measure these questions separately. Tilt, eyelid, mouth and brow movement are descriptive features. They do not determine mood, attention, comprehension or muscle activation.

---

# How the benchmark was built

*04 / Evidence and methods*

## What the input contains

[Ahn and colleagues](https://www3.cs.stonybrook.edu/~arunab/papers/etra20.pdf) collected eye movements from 95 participants reading four SAT passages. EyeTrack uses the [pinned fixation report](https://github.com/ahnchive/SB-SAT/blob/39a9b09df3b0423ee527d7860db225949424cd3d/fixation/18sat_fixfinal.csv). We selected reading rows whose preceding movement had no recorded blink. Angle, amplitude, mean speed, current fixation duration and pupil measurement had to be finite, with the latter four positive. Pupil availability affects inclusion. Pupil size does not enter the document predictor.

Ninety readers had at least 250 eligible events for each document. Each contributed four complete streams in source order, one per title. The titles were Dickens, Flytrap, Genome and North Pole. A complete stream here spans multiple pages. Each stream receives an independent prediction. The engine never forces one answer per title across a reader’s four trials.

**Angle + size + speed + pause**  →  **signed jumps**  →  **ordered groups**  →  **four scores**

## What stays hidden

The model receives four columns of measurements. It never receives text, page numbers, absolute gaze coordinates, interest areas, reader identifiers or comprehension scores. We need title labels to build training examples and score predictions. Reader identifiers keep related recordings in the same fold. Omitting these fields cannot remove information about format, sequence length, fatigue or trial order that is implicit in movement.

## How the engine learns

Convert amplitude and angle to signed horizontal and vertical components. Use gradual boundaries to assign weight to neighboring direction and distance bins. Compare several ways of tracking progress through a stream, including event order, distance, forward motion and probable line returns. Average local measurements over coarse and fine intervals. This gives readers with different speeds a common frame of reference.

Within each training fold, center and scale each column, floor the standard deviation at 0.00001 and clip standardized values to ±4. Divide each family’s linear similarity matrix by its feature count. Average the ten matrices, then solve a four-output ridge regression with regularization 0.5 and centered one-hot labels. The largest score gives the first choice. Its difference from the next score determines when to withhold. These scores are uncalibrated.

---

# Did the model reach 90%?

*05 / Performance, coverage and uncertainty*

**Only among accepted full recordings.** Five outer folds each held out 18 readers and trained on 72. For each fold we split those 72 readers into four inner folds. We used the 35th percentile of their out-of-fold score gaps as the cutoff. A held-out reader contributed neither features nor labels to fitting their own cutoff. Achieved coverage can differ from 65% because the distributions shift.

| Evaluation | Correct / scored | Accuracy | Reader bootstrap 95% interval |
|---|---:|---:|---:|
| Complete, always choose | 297 / 360 | 82.5% | 78.1–86.7% |
| Complete, accepted only | 231 / 252 | 91.7% | 87.4–95.3% |
| First 250 events, always choose | 184 / 360 | 51.1% | 46.4–56.1% |
| First 250, accepted only | 146 / 255 | 57.3% | 51.6–62.9% |
| Full events in random order | 154 / 360 | 42.8% | 38.6–46.9% |

The short-stream experiment retrained the model and its cutoff on short streams. The shuffled experiment trained and tested on shuffled events. The full-recording model in the app expects a comparable full reading. Its 0.185834 deployment cutoff comes from pooled out-of-fold margins before refitting on all 90 readers. Deployment performance requires fresh recordings.

## Where errors concentrate

| Actual / predicted | Dickens | Flytrap | Genome | North Pole |
|---|---|---|---|---|
| Dickens | 76 | 6 | 5 | 3 |
| Flytrap | 4 | 77 | 8 | 1 |
| Genome | 8 | 5 | 74 | 3 |
| North Pole | 3 | 13 | 4 | 70 |

The four rows each contain 90 readings. The selective rule called 68 Dickens, 54 Flytrap, 64 Genome and 66 North Pole readings correctly or incorrectly, grouped by true class. Flytrap had only 60% coverage. An average across accepted readings can hide this difference. Counting withheld readings as unresolved gives 231 correct accepted decisions out of 360, or 64.2%.

We resampled whole readers 5,000 times to keep their four readings together. These intervals describe variation across readers for the four observed titles and fixed predictions. They omit uncertainty from selecting model families, repeated experiments, refitting and new documents. The accepted interval extends below 90%. [Selective classification](https://proceedings.mlr.press/v97/geifman19a) motivates reporting both accuracy and coverage. [Cawley and Talbot](https://www.jmlr.org/beta/papers/v11/cawley10a.html) explain why a new evaluation is needed after model selection.

---

# Which measurements matter most?

*06 / Feature tests and competing explanations*

## Order dominates this comparison

| Model | Correct | Accuracy |
|---|---|---|
| Baseline, first 250 | 115 | 31.9% |
| 100 features, first 250 | 129 | 35.8% |
| Five stages, first 250 | 152 | 42.2% |
| Five stages, full | 234 | 65.0% |
| Final model, full | 297 | 82.5% |

The first three comparisons used one held-out reader at a time. The final model used five reader groups. The bars illustrate development stages. They do not isolate the effect of a single change. The most informative matched control is **82.5% versus 42.8%** when we shuffle event order within every full recording. Shuffling preserves the recorded events and their count, while removing much of their sequence. The remaining accuracy above 25% suggests that global differences still matter.

## The 100 additional measurements

Ten groups of ten cover horizontal and vertical displacement, amplitude, mean speed, inferred duration, fixation duration, short retracing, long returns, serial dependence and coupling between measurements. In the first 250 events the strongest individual feature was the proportion of movements from 1 to 1.5 degrees. Its nearest-centroid accuracy was 110/360, or 30.6%. A feature selected from 100 can win by chance. The accompanying CSV includes all results. Each removal effect applies to the entire family in the baseline-plus-100 model.

## Removing one family at a time

In an intermediate seven-family model, jointly recording the horizontal and vertical size of a jump added **1.94 percentage points** over removing that family. The paired interval was +0.83 to +3.33 points. Speed and timing added 1.39 points, with an interval of −0.29 to +3.06. Removing large vertical excursions cost 1.94 points, with an interval that includes zero. Short lines and changes of page remain plausible explanations.

In the deployed ten-family model, neighboring movement pairs had the largest estimated contribution, +1.11 points (−0.28 to +2.78). Progress through forward movement and segments between returns each contributed +0.83 points. All ten removal intervals include or touch zero. Overlap among features can hide shared value. We made multiple exploratory comparisons without a multiplicity correction. The evidence supports preserving order more strongly than it supports any single indispensable field.

---

# From gaze to words and letters

*07 / What remains unresolved*

## The unknown-text experiment

A study can successfully infer a reader’s task without identifying the text. [Shubi, Hadar and Berzak](https://aclanthology.org/2025.acl-long.280/) distinguished reading goals from eye movements, including models with text information. The question here is harder. We ask for the exact words of a document excluded from a reader’s training examples. A document name, a reading goal and a transcript are three different outcomes.

In a separate test, each reader trained on three texts and was tested on pages of the fourth, rotating the held-out text. The transcript came from ordered printed word areas for grading. Movement features excluded the visited-word labels. There were 95 readers, 2,046 eligible page readings and 249,801 reference words. These numbers come from the existing EyeTrack evaluation in results.json.

| Decoder | Word edits | Word error rate |
|---|---:|---:|
| Language only, same estimated length | 269,275 | 107.8% |
| Independent word choices | 257,053 | 102.9% |
| Neighbor attention with shuffled motion | 257,484 | 103.1% |
| Neighbor attention with ordered motion | 254,991 | 102.1% |

The decoder revises uncertain choices using words up to two positions away on either side. It made 2,062 fewer edits than independent choices. Insertions can raise word error above 100%. **No page matched exactly.** In a separate 380-reading test, grammar and suffix rules changed 55,103 edits to 55,074, a reduction of only 29 edits across 50,920 words. A grammatical guess is weak evidence of what the person actually read.

## Why A–Z needs a different experiment

Across 124,637 first visits to printed words with usable neighboring movements, the mean recall of a word’s initial was 5.77% over 24 observed initials. X and Z were absent as initials. The ordinary accuracy was 1.83% versus 16.13% for the most common training initial. Different class weights explain how macro recall can improve while ordinary accuracy falls. The folds excluded both a document and a reader group.

The isolated-letter experiment fixes the display position across A–Z. This removes a direct location shortcut. The shared cue can dominate the response, so there is no defensible table of universal letter-specific velocities. Test each reader on a later day. Report balanced accuracy, confusion by letter, tracking rejection and the 3.85% uniform baseline across 26 targets.

---

# What the application does

*08 / Implementation and interpretation*

## Research classifier and personal library

**Benchmark** accepts one chronologically ordered angular stream. Use columns `angle_deg`, `amplitude_deg`, `speed_deg_s` and `hold_ms`. Zero degrees points right. Up is positive. Use the mean speed of the preceding movement and the duration of the following fixation. Import 250–5,000 valid events. An angular file receives a class ranking and a margin check. A new title can still produce a confident wrong answer. This screen does not save the file.

**Known passages** keeps the existing personal result and adds a comparison that uses relative movement only. It compares signed jumps, cross-axis movement, returns, speed and pauses in order and by distance traveled. This needs at least four measured jumps and two usable recordings per candidate. Pixel and iris-width measurements do not have the angular calibration required by the public model.

**Alphabet** compares 13 measured timing and movement summaries plus a velocity spectrum. A secondary analysis uses 20 intervals of 90 ms. Each contributes X and Y displacement, average speed and two direction components reduced for small jumps. The 100 coordinates interpolate the recorded trace from −200 to 1,600 ms. The app skips this comparison if samples are too sparse. It displays how removing each of seven groups changes the first choice. These 100 coordinates are a different experiment from the 100 document features.

## Eye reflections and measurement quality

Use **Eye reflections** to check two reversed left-right sweeps and returns to center in ordinary light. The initial example uses synthetic images. The camera test checks repeatability, direction, drift and the size of the signal relative to noise. It cannot establish biological validity. A short A–Z practice run can identify poor cue following before a complete round.

For opted-in recordings, relative offsets are expressed as percentages of apparent iris diameter. The reference needs at least 12 usable paired frames and 60% coverage. The trial needs at least 18 and 60%. The noise floor uses the larger of half a pixel in normalized units and three robust reference deviations. Excessive pose or brightness change, ambiguous glints and disagreements between eyes can invalidate frames. These are pilot choices.

A secondary comparison mixes 85% gaze distance and 15% optical distance after normalization, using two or more usable optical examples per candidate. The weight is a hypothesis. The research corpus lacks matching face video. No optical or facial accuracy gain has been established. Saved trials contain derived signals and optional ratings in the local journal, files and configured PostgreSQL. The optical check itself stays in memory unless exported.

---

# What would change the conclusion?

*09 / Proposed validation plan*

## First priority • Break the link between wording and layout

Present the same text in several line widths and fonts. Create different texts with matching word lengths, line breaks, page counts and difficulty. Randomize order within reader. Record the same material on a later day. Train on one layout and withhold both a reader group and a layout. Include decoy documents outside the library to estimate false acceptance. If the score collapses when the lines move, describe the system as recognizing a reading pattern tied to presentation.

## Additional fields worth testing

| Priority and field | Why it could help | How to disprove the gain |
|---|---|---|
| 1. Correction after a probable return | A short second jump may reveal undershoot or line spacing. | Change line width and compare within equal-length recordings. |
| 2. Signed motion pairs and return interval | Sequence was the strongest control. A direction change may distinguish local repair from a return. | Shuffle within matched blocks and compare with the original order. |
| 3. Speed residual and pause change | Separate size-dependent speed from relative processing time. | Fit the size curve on training readers. Retest at matched amplitude. |
| 4. Eye agreement, glint noise and head tilt | Quality weighting could reduce false matches. | Compare coverage and errors with identical eligible trials and a quality-only baseline. |
| 5. Pupil change with brightness recorded | Apparent pupil size may help explain sensor drift. | Vary luminance at fixed text. Compare with and without correction against an independent tracker. |

## Decision rules for a new study

Freeze the feature set, number of candidates, error metric and cutoff before collecting the final test set. Use a separate pilot to estimate reader-to-reader and text-to-text variability for sample-size planning. Compare webcam and research tracker recordings in a consented subset. Record failed captures as well as successful ones. Retain only the measurements needed for the agreed test.

For an **all-reading 90%** claim, require the lower 95% bound to reach 90% on new readers with every eligible recording counted. For a **selective** claim, choose the minimum acceptable coverage beforehand and report accuracy and coverage together by title and device. For **unknown wording**, require lower word and character error than identical language-only and shuffled controls on unseen texts. Report exact matches separately. These are proposed acceptance rules, not results.

---

# Reproduction and review notes

*10 / Technical appendix*

## Reproduce the public benchmark

Use the Python 3.12 environment from the project and the pinned SB-SAT file linked in section 04. The programs check SHA-256 before processing. Run in a disposable copy of EyeTrack so that model exports do not overwrite the installed model. Replace `input.csv` with the path to the downloaded fixation report. The scripts report aggregates and save no participant videos.

```
python benchmark_hundred.py input.csv hundred.json
python benchmark_order.py input.csv order.json
python benchmark_lift.py input.csv lift.json
python benchmark_engine.py input.csv engine.json candidate.npz
python benchmark_rhythm.py input.csv rhythm.json
python benchmark_validate.py input.csv validation.json angular.npz
python benchmark_report.py .
python -B -m unittest -q
```

The final evaluation uses seed 17 for five reader folds, seeds 101–105 for nested threshold estimation, seed 171 for event shuffling and seed 1 for bootstrap sampling. The earlier model comparison, rhythm and single-feature studies were exploratory. The saved research model uses only the ten families in trajectory_engine.py. The 100-feature screen and the earlier models remain available for comparison. See METHODS.md for the letter, attention and grammar analyses.

## Scope of the literature review

This is a targeted narrative review of reading mechanisms, movement sensing, optical measurement, decoding and evaluation. Searches used PubMed, PubMed Central, journal and conference pages, ACL Anthology and the dataset repository. Terms included parafoveal preview, regressions, undersweep fixations, main sequence, photorefraction, gaze decoding, reading goals, webcam accuracy and selective classification. Sources are linked where their findings inform the design.

We prioritized primary experiments, reviews of reading models, measurement comparisons and methods with explicit outcomes. We distinguished studies with known text from prediction of withheld wording. We did not conduct duplicate screening, pool effect sizes or perform a systematic risk-of-bias assessment. Absence of a validating study in this review is not proof that a future sensor or method cannot work.

**Bottom line.** The best-supported engineering change is to preserve ordered two-axis motion and to expose uncertainty. The most valuable new experiment is to hold wording and layout apart. Until that experiment succeeds, the model should describe which known recording pattern it resembles and leave the underlying words unresolved.

---

# Reading and oculomotor control

*11 / Annotated references • Links open the paper or its publication record*

## Attention, lexical access and preview

**Rayner (2009).** [Eye movements in reading, models and data](https://pmc.ncbi.nlm.nih.gov/articles/PMC2906818/). A review of the behavioral benchmarks that a reading model must explain. Useful for setting time and distance scales.

**Schotter, Angele and Rayner (2012).** [Parafoveal processing in reading](https://pubmed.ncbi.nlm.nih.gov/22042596/). Reviews controlled preview experiments. A letter may contribute evidence before the eyes reach its position.

**Reichle et al. (1998).** [Toward a model of eye movement control in reading](https://pubmed.ncbi.nlm.nih.gov/9450374/). E-Z Reader connects stages of lexical processing with programming the next movement.

**Engbert et al. (2005).** [SWIFT and saccade generation during reading](https://pubmed.ncbi.nlm.nih.gov/16262468/). Spatially distributed activation provides a competing account of skipping and targeting.

**Kennedy et al. (2013).** [Frequency and predictability effects in the Dundee Corpus](https://pubmed.ncbi.nlm.nih.gov/22643118/). A natural-reading analysis of lexical predictors. Their effects depend on which timing measure is examined.

**Rayner et al. (2001).** [Predictability and initial landing positions](https://pubmed.ncbi.nlm.nih.gov/11248279/). Evidence for separating the determinants of where readers look from how long they look.

## Returns, repair and dynamics

**Inhoff, Kim and Radach (2019).** [Regressions during reading](https://pubmed.ncbi.nlm.nih.gov/31735836/). Distinguishes proposed mechanisms for short and long regressions. A basis for measuring both without assigning a mental state to either.

**Weiss (2020).** [The Information Gathering Framework](https://pmc.ncbi.nlm.nih.gov/articles/PMC7888242/). A cognitive interpretation of the relationship between inspection time and looking back.

**Slattery and Parker (2019).** [Processing implications of undersweep fixations](https://pubmed.ncbi.nlm.nih.gov/31325039/). A reason to record both a line return and the following correction.

**Bahill, Clark and Stark (1975).** [The main sequence](https://doi.org/10.1016/0025-5564(75)90075-9). Relates saccade size to dynamics. Establishes a baseline against which to evaluate additional speed effects.

**Harwood, Mezey and Harris (1999).** [The spectral main sequence of human saccades](https://pubmed.ncbi.nlm.nih.gov/10516327/). Shows why a trajectory spectrum is useful for testing movement models. The study does not supply a spectrum-to-letter dictionary.

---

# Measurement and validation

*12 / Annotated references • Sources of data, limits and evaluation methods*

## Measurement quality and state

**Matsuzaki et al. (2000).** [Saccadic reaction time across visually guided tasks](https://pubmed.ncbi.nlm.nih.gov/10793544/). Cue conditions change latency. Compare like tasks and record presentation timing.

**Leube and Rifai (2017).** [Sampling rate and detection during reading](https://pubmed.ncbi.nlm.nih.gov/33828659/). Compares mobile devices with a high-rate reference. Relevant when selecting a camera for event timing.

**Angele et al. (2025).** [Reading at different sampling rates](https://pubmed.ncbi.nlm.nih.gov/40490593/). A downsampling study that separates feasible aggregate reading research from short-event detection.

**Kaduk et al. (2024).** [Webcam eye tracking compared with EyeLink 1000](https://pubmed.ncbi.nlm.nih.gov/37821751/). A useful external benchmark for spatial error. Hardware and software differ from this prototype.

**Wyatt (2010).** [The human pupil and the use of video-based eyetrackers](https://pmc.ncbi.nlm.nih.gov/articles/PMC2948855/). Explains how scene brightness and pupil changes can affect the reported center.

**Wu et al. (2023).** [Digital imaging of Purkinje reflections](https://pubmed.ncbi.nlm.nih.gov/37140912/). Shows the optical and computational requirements for high-resolution reflection tracking.

**Bobier (1988).** [Quantitative photorefraction using an off-center flash source](https://pubmed.ncbi.nlm.nih.gov/3223511/). Describes the additional geometry required to estimate refractive error.

**Mathôt (2018).** [Pupillometry, psychology, physiology and function](https://pubmed.ncbi.nlm.nih.gov/31517190/). Reviews multiple influences on pupil size. **Barrett et al. (2019).** [Emotional expressions reconsidered](https://pmc.ncbi.nlm.nih.gov/articles/PMC6640856/). Reviews limitations in inferring emotion from facial movements.

## Data, prediction and uncertainty

**Ahn et al. (2020).** [Towards predicting reading comprehension from gaze](https://www3.cs.stonybrook.edu/~arunab/papers/etra20.pdf). Original SB-SAT investigation. The [public repository](https://github.com/ahnchive/SB-SAT) supplies the fixation report used here.

**Shubi, Hadar and Berzak (2025).** [Decoding reading goals from eye movements](https://aclanthology.org/2025.acl-long.280/). A separate classification target that helps distinguish purpose from wording.

**Geifman and El-Yaniv (2019).** [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a). Motivates the accuracy–coverage comparison. EyeTrack uses a simpler margin rule. **Cawley and Talbot (2010).** [Selection bias in performance evaluation](https://www.jmlr.org/beta/papers/v11/cawley10a.html). Explains how repeated experiments can inflate estimates.
