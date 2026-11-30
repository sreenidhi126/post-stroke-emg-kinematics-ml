# Post-Stroke Multimodal Movement Analysis — research dashboard (v16)

**What changed in v16** (built on v14, original dark colours kept)
- Combined signals page: the intro card ("Combined signals: healthy vs post-stroke") was removed.
- The test-patient Keep/Change table now shows only the combined model (EMG-only and kinematics-only rows removed).
- No model, data or result changed.

**What changed in v14**
- "3 · Combined signals" page: new table "Which algorithm each signal uses" (cross-validated balanced accuracy of LR / RF / SVM for EMG, kinematics and combined, chosen algorithm highlighted).
- New table "Test patients: stroke-probability per task": for ST01 and ST08, each task's median stroke-probability for all three signals with Keep (< 0.70) or Change (>= 0.70).
- No model, data or result changed.

**What changed in v13**
- **New page "EMG preprocessing"** (under My project, after Methodology): pipeline Raw EMG → 4th-order Butterworth band-pass
  20–450 Hz → zero-phase `sosfiltfilt` → filtered EMG → 84 features → ML model. Shows the exact filter frequency response
  (computed from the design, `backend/app/services/emg_preprocessing.py`), zero-phase vs causal filtering, raw vs filtered
  waveform, spectrum before/after, the no-notch decision (55–56 Hz peak) and a presentation summary.
- The website stores only extracted features, so the waveform and spectrum use a **synthetic signal labelled "Schematic
  example"**. To use a real trial, save it as `backend/reference_data/emg_raw_example.csv` (one column per channel, 1000 Hz,
  raw/unfiltered) and restart; the page then filters it with the same `sosfiltfilt` filter and labels it "Actual recorded trial".
- The filter parameters are the ones stated by the project author; the original extraction script is not part of this code base.

**What changed in v12**
- **Split 8 / 2:** training = 10 healthy + 8 stroke patients; test = **ST01 + ST08**, a pair chosen by the project from the 45
  possible 8/2 splits. Result: combined 93.3%, EMG-only 68.3%, kinematics-only 45.0% of test trials detected as stroke-like.
  All 45 splits are reported next to it (average: combined 67%, EMG-only 64%, kinematics-only 37%); recompute them with
  `python scripts\run_all_splits.py` (30-60 minutes), then `python scripts\run_research.py`.
- **New page "3 · Combined signals":** like the EMG frequency page, a healthy vs post-stroke matrix per task for the EMG-only,
  kinematics-only and combined signals (median stroke-probability per person; training people scored by cross-validation).
- **Missing values:** ST01 (all 5 Hand-to-head trials without shoulder data) is now a test patient, so nothing is left out of
  training; its Hand-to-head values use the training median for that task and the verdict is marked.
- **Test data:** ST01 and ST08 files.

**v11**
- **Movement + muscles:** the real-video option and the uploaded-recording option are removed; the left side is the 3D
  animation. The measure (mean frequency / median frequency / activation), group and follow/whole-trial controls are under
  the muscle diagram.
- **Test data:** every CSV in `test_data` is a complete file that can be uploaded on its own (3-patient file, one file per
  patient, synthetic two-session files). A valid upload opens the Task verdicts page directly.

**v10 (includes v9)**
- **Split (option A):** 3 stroke test patients (ST03, ST06, ST09) and 7 stroke training patients, with the v8 missing-value
  handling. Result: combined 45.6%, EMG-only 43.3%, kinematics-only 22.2% of test trials detected as stroke-like.
  The 4-patient split from v8 (tie at 50%) is reported in the research report as "also tried".
- **Dataset citation and EMG muscles** added to Methodology (Lucchetti et al., Sci Data 12:1904, 2025; figshare
  doi 10.6084/m9.figshare.c.7720187). The paper lists the 12 muscles but not the channel order; that is in `EmgVarName`
  inside the MATLAB files. Read from HS01 (`s(1).DataULdom(1).EmgVarName`): Ch1 DELPOS posterior deltoid, Ch2 DELML
  mediolateral deltoid, Ch3 DELANT anterior deltoid, Ch4 TRICP triceps, Ch5 BICEP biceps, Ch6 FLXCRR flexor carpi radialis,
  Ch7 FLXDIGS flexor digitorum superficialis, Ch8 EXTCRR extensor carpi radialis, Ch9 EXTDIGC extensor digitorum communis,
  Ch10 ABDPOL abductor pollicis brevis, Ch11 FDORS first dorsal interosseous, Ch12 ADDMIG abductor digiti minimi.
  Channels are labelled by muscle across the site and the muscle diagram is coloured in this order by default.
- **Test file:** `test_data\stroke_test_patients_preprocessed.csv` (3 patients, 90 trials).

---

**v8:**

**What changed in v8**
- **Test split:** 6 stroke patients train (ST01, ST02, ST05, ST07, ST08, ST10), 4 are tested (ST03, ST04, ST06, ST09).
  ST04 was added to the earlier three by a random draw (seed 20261125).
- **Missing values** (kinematics only, 70% valid-sample rule): filled from the same person's other trials of the same task.
  ST01's Hand-to-head kinematic trials (missing in all 5) are left out of kinematics and combined training; EMG still uses them.
  For new patients, a value missing in every trial of a task uses the training median for that task, and the verdict is marked.
- **Simpler website:** sidebar = My project / Test a stroke patient / Motion / More details (collapsed). Fewer numbers on each
  page; details are behind "Show" links. The deviation-score explanation was removed from Methodology.
- **Test file:** one CSV, `test_data\stroke_test_patients_preprocessed.csv`.

---

**v7:**

**What changed in v6 (stroke-patient testing design)**
- **Healthy data trains only.** Healthy participants (DataULdom) are used to train the models and for the healthy vs stroke
  difference pages. No healthy participant is tested.
- **Test = held-out stroke patients.** 3 of the 10 stroke patients (ST03, ST06, ST09, drawn once with seed 20261121) are kept
  aside. The models train on 10 healthy + 7 stroke patients. EMG-only, kinematics-only and combined use the same split.
- **Fixed threshold 0.70.** A trial is stroke-like when the model's probability is 70% or more, for all three modes. It is set
  by the project, not tuned on data. The "EMG vs Kin vs Combined" page reports stroke patients only.
- **Layout:** Research section directly under Overview (Methodology first). Healthy vs post-stroke and EMG frequency matrices
  now show the healthy and post-stroke group medians side by side.
- **Task verdicts (keep / change):** for each of the 6 tasks, median stroke-probability below the threshold = "Working → keep or
  progress", otherwise "Not working → change the task". With a `Session` column (baseline + follow-up) the change is shown too.
  This replaces the v5 deviation-based progress rule.
- **Test data:** `test_data\real\` now holds only the 3 held-out stroke patients; `test_data\demo\` holds synthetic two-session
  files built from them.

---

**v5:**
- **Movement view (video + muscles):** a real task video, or the 3D animation, side by side with an original 2D arm muscle
  diagram (front and back views). Muscles are coloured by EMG mean frequency, median frequency or activation (RMS), either
  following the movement in time or as whole-trial values. Sources: healthy group, post-stroke group, or the uploaded person.
  - Channel → muscle assignment is done by you in the page and saved in your browser, because the dataset's channel order is
    not verified. Unassigned muscles stay grey.
  - Put task videos in `videos\T1.mp4 … T6.mp4`, or pick a file on the page.
- **Progress & recommendations:** upload a file with a `Session` column (baseline + follow-up). Per movement the site reports
  "Showing improvement → consider stopping or progressing" or "Not showing improvement → consider changing", based on the change
  in deviation from healthy with a 95% bootstrap interval. These are suggestions to review with the therapist.
- **Test data:** `test_data\real\` (real files for all 30 participant × arm combinations) and `test_data\demo\` (clearly
  labelled SYNTHETIC two-session files for testing the Progress page). See `test_data\README_TEST_DATA.md`.

---

**v4:**

**What changed in v4:** dark interface; a more anatomical 3D model (tapered limbs with biceps/triceps/forearm
shapes, rounded palm with thenar and hypothenar pads, knuckles, natural finger lengths, nails, an opposable thumb,
a face, a seated posture with both forearms resting on the table); more natural reference motion (minimum-jerk
timing, shoulder-to-fingertip sequencing, hand pre-shaping during the reach, staggered finger closure, wrist extension,
an elbow-out hand-to-head pose); and a **Hand close-up** camera that follows the hand. The analysis and model
results are unchanged.

This website covers the full research comparison of healthy and post-stroke upper-limb movement. It includes:
- per-feature statistics comparing the two groups;
- EMG frequency analysis;
- EMG-only, kinematics-only and combined classifiers, tested on held-out participants;
- the upload workflow for analysing one person's recording.

## 1. Install (Windows, once)

1. Install **Python 3.11 or 3.12** from python.org, and tick "Add python.exe to PATH".
2. Install **VS Code** with the **Python** extension (Microsoft).
3. Unzip `post_stroke_web_v16.zip`. In VS Code use **File → Open Folder…** and choose the `post_stroke_web` folder.
4. Open a terminal with **Terminal → New Terminal** (PowerShell), then run:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, answer `Y`,
and activate again. Then press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `backend\.venv`.

## 2. Run the website

```powershell
cd backend            # skip if already there
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000. You can also use the VS Code **Run and Debug** panel → *Website (FastAPI backend + built frontend)*.
Stop the server with `Ctrl+C`.

The trained results are already in `backend\research_results\`, so every page works straight away.

## 3. Retrain the models and recompute the statistics (optional)

```powershell
python scripts\run_research.py            # about 1 minute
python scripts\run_research.py --stats-only   # statistics only, a few seconds
```

By default this reads `reference_data\reference_trials.csv`, an exact column copy of your
`primary_combined_dataset.csv`. To read the project file directly:
`python scripts\run_research.py --data "C:\...\Post_Stroke_ML_Project\results\matched_trials\primary_combined_dataset.csv"`.
Reload the browser afterwards; the API picks up the new results automatically.

Run the logic checks with `python tests\test_pipeline.py` (expected output: `12 checks passed`).
Regenerate the test files with `python scripts\make_test_data.py --results "C:\...\Post_Stroke_ML_Project\results"`.

## 4. 3D recorded-movement animation (needs your MATLAB files)

The prepared CSVs hold only per-trial summary features, so the 3D view shows **reference** animations
(always labelled "illustrative, not measured") until you export per-frame joint angles.

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
# 1. one or more participants (file stems as in your data folder)
python scripts\extract_angle_timeseries.py --data "C:\...\Post_Stroke_ML_Project\data" --participants ST03 "HS01 (1)"
# 2. optional: healthy time-normalised reference curves from all 20 files (reads every .mat, ~1-2 min)
python scripts\extract_angle_timeseries.py --data "C:\...\Post_Stroke_ML_Project\data" --build-reference
```

Fields read from each `.mat` file (the same ones your `extract_kinematic_features_70.py` uses): `s.KinFreq`, `s.DataULdom` / `s.DataULpleg` /
`s.DataULnonpleg` → task structs in TaskIndex order → `Angles` (19 × N) and `Events.Start` / `Events.End` (1-based frames). Angle19 is dropped.
Missing samples stay empty.

Output: `timeseries_exports\<ID>_angle_timeseries.csv`. In the website go to **Upload dataset**, drop that CSV (optionally with the
participant's feature CSVs from `sample_uploads\`), then **Analyse**, then **3D hand & arm animation** → **Recorded data**.
With only the time-series file the kinematic analysis still runs: features are computed with your project's method. There is no EMG in that case.

**Check this mapping:** the recorded angles drive the rig through `frontend\src\three\movements3d.js` (`RECORDED_MAP`). The dataset's sign
and zero conventions are not documented, so every `sign` is 1 and every `offset` is 0. For example, if forearm rotation is really
`ElbowRot` rather than `WristPron`, change the `target` there and run `npm run build` (or ask me). The graphs always show exact values.

## 5. Pages

| Sidebar | What it shows |
|---|---|
| Overview | project summary |
| EMG preprocessing | filter design and frequency response, zero-phase filtering, raw vs filtered EMG, spectrum, notch decision, 7 features |
| Upload dataset / Dataset validation | upload a person's feature CSVs; schema and quality checks |
| Movement dashboard | key result + six movement cards (group differences, frequency, per-movement model accuracy, data quality) |
| T1–T6 movement analyses | tabs: 3D movement & joint angles, healthy vs post-stroke, EMG frequency, model performance, activity map, uploaded recording |
| Healthy vs post-stroke | effect-size heatmaps and participant box plots for every EMG and kinematic feature |
| EMG frequency analysis | MNF/MDF (and RMS/MAV/variance) by channel and movement, Mann-Whitney + Cliff's δ + FDR |
| EMG vs Kin vs Combined | the 3 modes on the held-out stroke patients only: detection rate at 70%, per task, per patient, task verdicts |
| Model training & testing | split IDs, trial counts, preprocessing, algorithms, training vs CV vs test |
| Task verdicts (keep / change) | upload a stroke patient (1 or 2 sessions): working → keep / not working → change, per task and per mode |
| 3D hand & arm animation | interactive limb, six reference animations, recorded playback, angle cards, angle-vs-time graph, colour overlays |
| Joint-angle analysis | 18 named angles per movement: relevance (healthy ROM), healthy vs post-stroke min/max/ROM/mean/SD, box plots |
| Colour-coded activity map | Mode A EMG activation, Mode B kinematic deviation, Mode C data quality; group or uploaded recording |
| Overall research report | conclusions generated from the computed results, joint-level summary, limitations |

## 6. Experimental design (fixed before the results were seen)

- **Split:** by participant. Train: 10 healthy (dominant arm) + 7 stroke (affected arm). Test: 3 stroke patients only (seed 20261121). Non-affected arm not used.
- **Pipeline:** median imputer → standard scaler → classifier (class weights balanced), fitted on training data only (also inside every CV fold).
- **Algorithm choice:** 4-fold participant-grouped CV on the training people; Logistic Regression, Random Forest and RBF-SVM compared per mode.
- **Threshold:** fixed at 0.70 for all three modes (not tuned on data).
- **Best mode:** highest share of test stroke trials detected as stroke-like; equal shares = no single best mode.
- **Verdict:** per patient and task, median stroke-probability < threshold → working (keep / progress); otherwise not working (change).
- **Statistics:** one median per participant, Mann-Whitney U, Cliff's δ, Benjamini–Hochberg FDR within each feature family and movement.

## 7. Folder structure

```
backend/app/research/ml_pipeline.py   split, tuning, evaluation, repeated splits, verdict
backend/app/research/group_stats.py   per-feature group statistics
backend/app/research/results.py       serves results; predicts uploaded recordings (refuses training participants)
backend/scripts/run_research.py       runs both and writes backend/research_results/
backend/app/services/...              upload validation + healthy-reference deviation analysis
backend/app/services/angle_series.py  MATLAB time-series reader, per-trial stats, normalised profiles
backend/app/services/activity.py      colour-map rules (EMG / kinematic deviation / quality)
backend/scripts/extract_angle_timeseries.py   .mat -> per-frame angle CSV (+ healthy reference curves)
frontend/src/three/gl.js              small WebGL renderer (no three.js needed)
frontend/src/three/rig.js             anatomical arm/hand/body geometry, forward kinematics, IK (with posture constraints) for reference poses
frontend/src/three/movements3d.js     six reference animations + recorded-angle mapping
frontend/src/three/Viewer3D.jsx       interactive viewer (orbit, zoom, play/pause, speed, phases)
frontend/src/pages/...                React pages (prebuilt into frontend/dist, so Node is not needed)
sample_uploads/                       ST03 and HS03 are held-out test participants (model predictions shown);
                                      ST01, ST06 and HS02 are training participants (predictions withheld)
```

To edit the UI with live reload, install Node.js LTS, then run `cd frontend; npm install; npm run dev` and open
http://localhost:5173 (keep the backend running). `npm run build` rebuilds `frontend\dist`.

## 8. Verification status

- **Tested in the build environment:** all analysis and modelling code, an independent recomputation of the primary-split
  metrics with fresh code, and the full UI flow in Chrome, including the WebGL 3D view for all six movements.
- **Tested only with a synthetic file:** the MATLAB time-series extractor and the recorded-data animation. The synthetic file uses
  sine waves in your file layout, made by `tests\make_synthetic_mat.py`. They have not yet run on your real `.mat` files.
- **Not executed there:** `app/main.py` and `app/api/routes.py` (the FastAPI layer) were only syntax-checked, because
  FastAPI could not be installed in that environment. The browser test used a stand-in server calling the same handlers.
