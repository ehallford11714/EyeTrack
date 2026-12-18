# EyeTrack user guide

[Research results](README.md) · [Desktop app](#desktop-app) · [Python commands](#python-commands) · [Storage and privacy](#storage-replay-and-privacy)

## Augmented alphabet test

Open **Alphabet** and choose **Start augmented test** after recording at least one usable example of every letter. Choose three, six or all remaining letters. Press Space in the camera preview. Follow the calibration dots and look from the left dot to each letter and back. A short break separates groups of three. Finish the final drift check to save the session. Esc cancels the current session. Subsequent sessions prioritize letters with the fewest usable pilot tests.

Each real training trace gets up to 16 deterministic, in-memory variants. The augmenter perturbs timing by up to 0.55 frame while pinning the cues, adds up to 1.5° of rotation, ±3.5% spatial scale, ±12 px of position offset and small gaze noise. Each derived trace must pass the normal feature extractor. These perturbations are experimental assumptions. They add no new independent observations. The standard two-real-example requirement is unchanged.

The pilot compares the same fresh gaze trace against every letter using the original and augmented training sets. Both use a scaled distance across 13 features plus a spectral distance. The augmented version pools related traces with a soft minimum and gives each original equal weight within its letter. The control uses the originals alone with identical feature scales. No face, glint, keyboard response, prompt letter or trial position enters the predictor. Guesses are forced rankings without a validated confidence cutoff. The comparison reports top-one and top-three hits, rejections, wins and losses for the current training set. History preserves earlier runs when the training set changes. Training variants never enter the journal or the accuracy denominator.

The in-memory `augment.stress_check(bank)` simulation applies stronger perturbations and removes a frame. The probe and training sets share original sources. This checks robustness to a synthetic transformation only. Use the webcam trial comparison to assess performance across independent captures.

## 100 blind webcam readings

Select **Blind study** in the sidebar for ten resumable blocks of ten readings. Randomized layouts and five matched passage pairs help test whether eye movements distinguish the words. Predictions stay hidden until completion. The results compare predicted wording against two controls and report a separate ten-way recognition score. See [the study protocol](BLIND-STUDY.md) for instructions and scoring.

## Research review and inference

Open **Benchmark** for the [literature review and reproducible analysis](LITERATURE.md), the 100-field screen and local angular inference. The four-title model scored **82.5% overall** and **91.7% on 70% of recordings** with an uncertainty cutoff. This is an exploratory SB-SAT result. It has no established accuracy for an ordinary webcam or a document outside those four titles. The [printable review](web/review.html) opens offline.

Use **Eye reflections** for a synthetic software test or a voluntary 10-second camera check. With reflections enabled for training and testing, a secondary comparison reports the added signal on the same trials. **Alphabet** offers a short three-letter practice round, 100 trajectory coordinates, and a feature-group comparison. **Known passages** also scores ordered movements without absolute positions. These comparisons keep the original judgment visible.

## Desktop app

Double-click **Start-EyeTrack.cmd** on Windows. The dashboard uses a local Python service and a dedicated browser window. It opens without starting your camera. The launcher uses 64-bit Python 3.12 with Tk. The first setup needs internet access for the packages. All inference runs locally.

The launcher opens **Unknown text** first. **Seed 1** still compares five synthetic reconstructions from a shared sparse matrix. The 630 withheld points test reconstruction only.

### Read a passage outside the app

1. Open the text in another window or on paper. In **Unknown text**, select **Zero-shot** and **New reading**. Keep the camera stationary and the page in front of you. Press Space at preview and bring the text forward. Wait for **Read now** and click **Finish reading** once done. Esc cancels while the camera window has focus. The model observes relative iris movements. It receives no screen contents, candidate passages, letter locations, facial expressions or user transcript.
2. Read the speculative guess, expand the alternatives and optionally grade it once using the actual passage. The answer is entered after prediction. Zero-shot uses no paired eye/text examples. Its unrelated English prior can produce nonsense or plausible words without identifying the source. The model recovered no exact pages in the benchmark.
3. For a personalized model, select **Record practice text**, complete a new reading and label it afterward. Three distinct texts unlock the experimental model. The same reader should supply a fresh, unseen test passage. Training and graded readings remain separate. This minimum only enables a pilot. Match by reader, lighting, display and print size. Keep the camera feed unmirrored.
4. Use **Independent readings** on this screen to revisit or forget these recordings. JSON files, SQLite and PostgreSQL contain saved derived movements, guesses and any entered text. The default launcher enables PostgreSQL with `app.py --postgres --motion`. A CSV import expects a single interval with `ms,u,v` columns for relative iris offsets in eye widths. The optional phase column selects rows marked `read`.

### Known passages and letters

1. In **Passages**, select at least two passages or add your own short texts. Choose **Train selected**. Keep the reader, screen layout, device and lighting consistent. Press Space at the preview. Look at the dots and read each passage naturally. Each appears twice.
2. After two usable examples per passage, choose **Blind test**. The display selects one learned passage. The classifier scores only the gaze recording against the library. Inspect candidate paragraphs, alternate landing sequences and masked positions. Dots mark unsupported locations. The nearest match can be wrong, especially for similar layouts.
3. In **Alphabet**, collect at least two usable outward and return movements per letter. Each round prioritizes letters with the fewest examples. Then test all 26 letters in random order. A repeatable letter-specific eye signature is a hypothesis. The natural reading task uses a separate model.
4. **Timing & mood** compares optional self-reported pleasantness and activation with behavioral measurements. The optional keyboard check asks you to type six letters. Timing cannot diagnose mood, fatigue or comprehension.
5. **History** reopens saved trials and lets you forget individual recordings. Removing a training example affects future predictions. Prior predictions stay as recorded. Use **Remove note** to forget a session's check-in and key responses.
6. In **3D studio**, drag the control points in the front and side views, or select a saved trial. Rotate the mesh by dragging it. Use the mouse wheel to zoom. Change the number of retained spectral bins on constructed signals to see the effect on accuracy. **Export OBJ** saves the rendered geometry. A recording with only X and Y supports time, speed and spectrum views. Paired projection mode requires additional information supplied by the editor.

7. To compare gaze with gaze plus facial movement, leave **Include facial movement alongside gaze** checked during training and the blind test. Clear it for gaze alone. The app records relative head tilt and visible facial changes when it has enough usable frames. Keep a natural posture. For each candidate, collect two usable face summaries. **History** opens individual results. **Storage** compares both methods on the same eligible blind tests.

### Storage, replay and privacy

For the PostgreSQL copy, install the [Windows PostgreSQL binaries](https://www.postgresql.org/download/windows/) with `initdb` and `pg_ctl`. PostgreSQL 18 was tested. To select an installation explicitly, set `EYETRACK_PG_BIN` to its bin folder. EyeTrack manages a separate cluster under `local_data/postgres` on 127.0.0.1, using port 55439 or another free port on first setup. It leaves existing Windows database services alone. Windows protects the private database key for the current user. The key does not encrypt the trial files or database contents.

The local SQLite journal is authoritative. After capture, import, deletion and startup, the app exports trials into `local_data/traces` and mirrors them to database `eyetrack` under `studio.trials` and `studio.saccades`. Ratings and keyboard responses stay in SQLite. The simulation has a separate `seed-1.json` and `studio.demonstrations` table. If sync fails, check **Storage** and choose **Sync now** after resolving the issue. The mirror may be stale until sync succeeds. A forgotten trial disappears from the live database and unchanged exported files on successful sync. This does not erase copies you exported separately, backups or database logs.

Treat all files as sensitive. Back up the journal with EyeTrack closed. Keep the journal with its own data directory. Starting with an empty journal will synchronize an empty trial library to the associated mirrors. To run just the journal and file archive, omit `--postgres`. Set `$env:EYETRACK_TEST_POSTGRES='1'` before running the tests to exercise a disposable local cluster with synthetic trials.

The app stores data in `local_data/eyetrack.sqlite3` on this computer. The file is outside Git and is not encrypted by the app. Use a separate data directory for each reader. For example, run `.\.venv\Scripts\python.exe app.py --data local_data/reader2` in PowerShell. No face images are saved in the new app. The server listens only on the loopback interface. Close the app window to let it time out. The original CLI sessions under `runs/` are kept separate.

Use **Import gaze CSV** for fresh predictions on time-stamped, calibrated gaze. Earlier `samples.csv` files with a single reading interval are accepted. An import cannot establish ground truth. Do not use a transformed copy of a training recording as test data. The duplicate check catches identical signatures only.

Use **Save matrix** to export a sparse velocity representation. Run `.\.venv\Scripts\python.exe codec.py eyetrack-synthetic.matrix.json decoded.csv` with the actual filename to reconstruct approximate coordinates. Keep matrix files private. The app can reconstruct eye movements from them.

To reproduce the demo errors, run `.\.venv\Scripts\python.exe seed.py`. For the 120 Hz estimate from the demo's matrix, run `.\.venv\Scripts\python.exe codec.py seed-1.matrix.json seed-120.csv --rate 120`. Use `--rate 30 --refine` for the refined native grid. Keep reconstructed files separate from measurements.

See [Methods and studies](METHODS.md) for the time and angle conventions, research anchors, baseline rules and limitations. Run `.\.venv\Scripts\python.exe -m unittest -v` in the project folder for the camera-free tests.

## Original single-passage position test

Use **Start-Webcam.cmd** to run the separate Reading Lab experiment and estimate where a reader paused on a known passage. The app checks spatial accuracy on separate dots and cued letters before labeling any free-reading fixations. Several letters can be processed during a single fixation.

### First position test on Windows

1. Double-click **Start-Webcam.cmd** inside the EyeTrack folder. The launcher uses 64-bit Python 3.12 with Tk and the Python launcher. It installs dependencies into a local environment if needed.
2. Use one consenting reader, one stationary screen and a face-facing webcam. Keep your whole face in view, use even front lighting and avoid reflections on glasses. Keep your head still. You can see your mirrored preview while setting up.
3. When the preview shows **Tracking both eyes**, press **Space**. Exit with **Esc**. Look directly at each dot, then at the highlighted letters. Read the short passage naturally. Follow the final three dots. The full test lasts about 53 seconds after you press Space.
4. The local HTML report opens at the end. Click **Validation** to see the held-out errors and **Reading** to replay the passage. Select a landing or event to jump to it. The console prints the output path. Sessions are in `runs` under the directory you launched from.

The webcam opens only in live mode. Recording is **off by default**. The app saves local eye features, face position, timestamps, stimulus text, gaze points and reports. These can be sensitive. Use a private folder and remove sessions when finished. `--record` also stores face video, including a partial file if cancelled. The capture and analysis code sends no data to a server.

## Python commands

For a fresh PowerShell setup, open the folder containing `reading_lab.py`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$python = ".\.venv\Scripts\python.exe"
```

If you already ran the launcher, you can skip the first two commands. OpenCV is included in `opencv-contrib-python`. Keep this environment separate from other OpenCV builds.

```powershell
# Camera-free verification with a synthetic moving pupil
& $python reading_lab.py demo --out demo-clean --open
& $python reading_lab.py demo --drift --out demo-drift --open
& $python -m unittest -v

# Standard face webcam session and a custom passage on a second camera
& $python reading_lab.py live --open
& $python reading_lab.py live --camera 1 --text "BIRDS FLY|OVER THE|LAKE" --seconds 8 --seed 42 --open

# Save video only with the participant's consent, then analyze it offline
& $python reading_lab.py live --record --out trial01 --open
& $python reading_lab.py video trial01\reader.avi --session trial01\session.json --out decoded --open

# Compare against a spatial-only model using the saved features, no video needed
& $python reading_lab.py replay trial01 --prior 0 --out spatial-only --open

# Export eye features from an existing face video that lacks calibration
& $python reading_lab.py video face.mp4 --out eye-features
```

Use a fresh output folder for each command or omit `--out` for a timestamped folder. Custom text supports one to three lines separated by `|`, up to 24 English letters or spaces per line, with at least three letters overall. Shorter lines give more horizontal room, up to the pitch cap. Adjust the duration so the participant can finish comfortably. The test does not stop automatically when a reader finishes.

## Interpreting the results

- **Tracking** counts usable frames in the reading interval. The requested camera rate can differ from the processed rate. The console reports recent tracking coverage, stable intervals and the latest movement while reading. The final check controls release of all letter estimates.
- **Prompted cells** measures how often the gaze estimate landed inside the cued cell. Missed trials count as errors. This test uses scrambled letters in the same locations as the passage. It does not score free reading.
- **Candidate landings** follow the estimated time order. Repeated letters have distinct row and column positions. A dash indicates an uncertain event. A break marks a reset after missing data or a long gap.
- **If letter estimates are withheld**, inspect the validation plot and reasons. Recenter the camera, reduce reflections, keep the head steady and try fewer characters across the screen. If measurements remain poor, use a coarser target task or a dedicated tracker. Do not lower the gates to claim success.
- **If no events appear**, check valid frames and their jitter. The default filter requires at least three consecutive detections spanning 100 ms inside a box of 0.78 cell widths and line heights. `--min-ms` and `--spread` support sensitivity checks. Larger tolerances can merge movements.
- If the camera is busy or inaccessible, close competing camera apps and try `--camera 1`. For a failed calibration, raw samples and the plan are kept for diagnosis. A flat or insufficient calibration cannot produce a gaze report.

| File | Contents |
| --- | --- |
| `report.html` | Standalone local report with replay and validation plot. Requires JavaScript. |
| `session.json` | Text, timed target schedule, display settings encoded by the layout convention, mode and optional frame times. |
| `samples.csv` | Session time in milliseconds, phase, feature validity, eye ratios, face center and width, and mapped X/Y where possible. |
| `targets.csv` | Held-out, prompted and drift target errors in stimulus pixels. |
| `fixations.csv` | Start, end, duration, movement, displacement, candidate or abstention reason. Row/column start at one. Cell IDs start at zero and omit spaces. |
| `summary.json` | Layout, calibration matrix, gate results, event list, model settings and trace. |
| `reader.avi` | Optional face recording. Use its sidecar timestamps for analysis. Playback in ordinary players assumes 30 fps. |

## Existing video

A face video alone provides eye features. Mapping these to letters requires a matching display layout, timed calibration and checks from **that same recording**. Eye motion alone cannot reveal an unknown passage. Do not attach a schedule from an unrelated test.

The guided app produces a synchronized `session.json`. To inspect the format without a camera, run `& $python reading_lab.py plan --out example-plan`. Each segment uses an inclusive `start_ms`, exclusive `end_ms` and optional `settle_ms`. Dot targets are X/Y in the virtual 1200 × 720 stimulus, origin at top left. Cue targets also reference the zero-based cell ID in reading order. The layout function in `protocol.py` defines the centers. The current importer supports this fixed layout only. Reproduce the stimulus and timestamps exactly for external capture. A recorded `frame_times_ms` list must match the decoded frame count. Otherwise file presentation times are used, with a frame-rate fallback. `--fps 30` forces constant timing only when no timing list is present.

The default video backend expects one face. `--mode pupil` accepts a stationary, tightly cropped, high-contrast single-eye view. Its blob detector is also used for the generated test fixture. It is unsuitable for a full face.

See [Research and validation](RESEARCH.md) for the model, evidence, limits and next experiment.
