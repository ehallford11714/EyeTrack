# The 100-reading webcam study

## Run the test

1. Double-click **Start-EyeTrack.cmd**, choose **Blind study** and select **Start block 1**. You can also run `.venv\Scripts\python.exe app.py --postgres --blind` from the project folder. The camera starts only after you choose **Open webcam**.
2. Use one consenting reader per study. Sit in steady light with a stationary webcam. Keep your head centered and keep the screen distance and zoom constant across sessions.
3. Press Space after the preview tracks both eyes. Look at the center dot. Read the text once at your natural pace, then press Space. The reading window accepts a response after 2.25 seconds. After a minute it pauses and leaves that slot unfinished.
4. Press Space again when ready for the next reading. If tracking was poor, the same reading returns. Esc pauses and closes the camera. The current unfinished reading is discarded. Completed readings are saved independently, so you can quit between readings or blocks.
5. After 100 usable recordings, review the original and predicted wording, the control predictions and the separate known-passage choice for each trial. **Save results** downloads a local JSON file. It includes the references, guesses, diagnostics and scores. It omits the detailed movement streams. **New study** preserves the completed study and makes a fresh schedule with the same passages.

## What is randomized

There are ten original English passages of 20 words each, organized as five pairs with identical word lengths, spaces and punctuation. The words were chosen from the existing 400-word English vocabulary so the targets are representable. This is deliberately a restricted language test. Avoid reading the stimulus definitions before your session.

Each passage appears exactly once in each of ten layouts. Two fixed-width fonts are crossed with five column widths. Size and line spacing vary with width. Every block contains all ten texts and all ten layouts once. A randomized rotation balances combinations across the study. The order within each block is independently shuffled, avoiding an immediate repeated passage at the boundary. A block resumes at the same pending slot. The final report includes the actual layout and target used on each trial.

Only the decoder is blind. The reader sees the text and the acquisition process knows which prompt to display. The study uses an input boundary, not a security boundary against someone inspecting local files. The UI hides predictions, results and the future order while the study is in progress. Source code and local storage are accessible to the computer owner.

## What goes into the engine

OpenCV reads frames in memory and the existing MediaPipe tracker estimates the center of each iris relative to the eye corners. The detector measures changes in normalized offsets. The signal must meet the Unknown text gates including at least 15 fps, 72% usable tracking, no gap over 500 ms and four detected movements. Invalid and duplicate streams do not fill a study slot. The app logs rejected attempts. A pause or cancellation before submission creates no attempt.

**Primary endpoint** is exact agreement of predicted wording with the normalized reference. The frozen engine receives a numeric array of angle, amplitude in eye widths, estimated mean speed, movement duration and interval since the previous movement. It uses the existing zero-shot dependency and morphology decoder with a fixed unrelated English prior. It gets no passage candidates, word count, absolute landing positions, screen capture, face features, layout, trial metadata or answer key. It does not train on earlier trials. Predictions and a digest of the inputs and outputs are computed before scoring. The digest detects accidental changes and is not a cryptographic audit of the acquisition process.

The same decoder receives shuffled length cues and, separately, a constant cue of 4.5 for each inferred slot. The latter control still has the estimated output length. The report compares word and character edit rates against both. The prediction is also compared with its matched alternative by word edits. The first block is reported separately as the ten first encounters within this study. Subsequent readings can reflect learning and memory.

**Secondary endpoint** is ten-way recognition after the last successful reading. For each query the scorer excludes every reading in its block and every reading in its layout. It draws eight of the remaining recordings per candidate using a reproducible independent seed. It constructs prototypes from ordered signed movements, relative speed and size, pauses, pairs, travel progress and movement count. It scales features on the reference set. Each query is scored independently. It never forces a distinct title for each trial. The report shows the top choice, a shuffled-query control and a count-only control. A separate comparison limits the choice to the true matched pair. That comparison uses the known pair in grading only. The nominal baselines are 10% for ten titles and 50% within pairs. Tied distances use the smaller fixed index.

## Interpret the results

Word and character errors use edit distance summed over trials divided by the reference total. Normalization retains lowercase English words with single intermediate spaces. Character error includes those spaces. Insertions can raise either rate above 100%. A movement benefit should lower error relative to both controls and distinguish the correct text from its matched alternative. A good ten-way score by itself cannot demonstrate recovery of the wording.

These are 100 observations from one reader and ten repeated texts. They are statistically dependent. Do not treat them as 100 independent participants or claim population accuracy. Check rejections, first exposures, per-layout variation and paired discrimination alongside overall scores. Replication with new readers, unseen passages and different display conditions is needed. This task does not measure comprehension, diagnose mood or estimate refraction.

## Local storage and verification

The SQLite journal stores the private schedule in blind_runs. Attempts use the isolated blind100 task. Each success is committed before the next prompt. The first 99 guesses remain unchanged while the final transaction appends separate known-set comparisons. The app mirrors trial JSON files, PostgreSQL studio.trials and studio.saccades at the end of a block, on pause and on restart. Locally recorded targets and derived movement events are sensitive. No video or full landmark mesh is retained. UI deletion applies to an entire study including managed mirrors. External exports must be managed separately.

Run `python -B -m unittest test_blind -v` in the project environment to exercise schedule balance, paired typography, inference isolation, recovery from interrupted collection, grading and all 100 slots using synthetic traces. Set EYETRACK_TEST_POSTGRES to 1 for the temporary PostgreSQL test. The synthetic fixtures never enter participant history. See [the review](LITERATURE.md) for the distinct four-document experiment and scientific context.
