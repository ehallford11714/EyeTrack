# EyeTrack

EyeTrack runs the Reading Lab webcam experiment locally to estimate **where a reader's eyes paused on a known passage**. The app checks its spatial accuracy on separate dots and cued letters before labeling any free-reading fixations. Several letters can be processed during a single fixation. The output cannot determine what a reader recognized or understood.

## First session on Windows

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
