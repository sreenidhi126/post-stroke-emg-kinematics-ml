# Multimodal EMG and Kinematic Features for Detecting Post-Stroke Upper-Limb Movement Patterns

K. Sai Sreenidhi (BL.EN.U4RAE24028), G. Shree Ram (BL.EN.U4RAE24020), Prakash Marimuthu
Department of Mechanical Engineering, Amrita Vishwa Vidyapeetham, Bengaluru

---

## 1. What the project does

A public dataset of 10 healthy people and 10 post-stroke patients doing six arm and hand tasks
(T1 ball grasp, T2 big cube, T3 small cube, T4 hand-to-mouth, T5 hand-to-head, T6 pronation-supination)
is used to compare three inputs for telling post-stroke movement apart from healthy movement:

- **EMG only** - 84 features (12 muscles x 7 features)
- **Kinematics only** - 126 features (18 joint angles x 7 features)
- **Combined** - all 210 features

Steps:

1. EMG is band-pass filtered (20-450 Hz, 4th-order zero-phase Butterworth), cut into 250 ms windows
   (50% overlap) and described by RMS, MAV, variance, waveform length, zero crossings, mean and median frequency.
2. Each joint angle is described by mean, SD, min, max, range of motion, mean absolute velocity and RMS
   (an angle is used only if at least 70% of its samples are valid).
3. Missing kinematic values are filled with the same person's task median, otherwise the training-set task median.
4. Logistic regression, random forest and SVM are compared with 4-fold cross-validation grouped by person.
5. Models are trained on 10 healthy + 8 post-stroke people and tested on 2 post-stroke patients
   (ST01, ST08) who are never seen in training. The whole test is repeated for all 45 possible patient pairs.
6. For each test patient and task, the median stroke-probability of the 5 trials gives the verdict:
   below 0.70 = **Keep** (movement close to healthy), 0.70 or above = **Change** the exercise.

---

## 2. Folder structure

```
README.md            this file
PROJECT_INFO.docx    project information form
requirements.txt     Python libraries
code/
  models/            training, testing and statistics code (produces every number in the paper)
  preprocessing/     EMG and kinematic feature extraction and data-quality scripts
  website/           FastAPI + React website
data/
  reference_trials.csv     599 trials x 210 features (input to the models)
  per_participant/         the same data split into one folder per participant (HS01-HS10, ST01-ST10)
  README.md                column description and link to the original dataset
results/
  tables/            model_results.json, all_splits_8_2.json, group_statistics.csv, show_tables_output.txt
  figures/           figures used in the paper
  website_screenshots/
paper/               IEEE paper (main.tex, figures, PDF)
slides/              presentation (.pptx and .pdf)
```

---

## 3. Step-by-step: run the project (Windows, VS Code)

### Step 1 - Install Python (once)
Install Python 3.11 or newer from https://www.python.org/downloads/ and tick **"Add python.exe to PATH"**
during installation.

### Step 2 - Get the project
Either download this repository (**Code -> Download ZIP**) and extract it, or clone it:

```
git clone <this-repository-link>
```

### Step 3 - Open it in VS Code
**File -> Open Folder...** and select the project folder (the one that contains this README).
Open a terminal with **Ctrl + `** (the key under Esc).

### Step 4 - Install the libraries (once)

```
pip install -r requirements.txt
```

Expected: it ends with "Successfully installed ..." or "Requirement already satisfied".

### Step 5 - Show all results (a few seconds)

```
cd code\models
python scripts\show_tables.py
```

Expected: 7 tables are printed - modes and chosen algorithms, cross-validation accuracy,
test detection rates (Combined 93.3%, EMG 68.3%, Kinematics 45.0%), per-task results,
Keep/Change verdicts and the 45-split summary (67.1%, 63.6%, 36.7%).

### Step 6 - Retrain everything from the data (optional)
Still inside `code\models`:

```
python scripts\run_research.py
```

Trains all models, tests ST01 and ST08, computes the verdicts and the group statistics
(a few minutes). Results are written to `code\models\research_results\`.

```
python scripts\run_all_splits.py
```

Repeats the whole experiment for all 45 patient pairs (30-60 minutes).
Retraining reproduces the saved results exactly.

### Step 7 - Run the website

```
cd ..\website\backend
python -m uvicorn app.main:app --port 8000
```

Wait for `Uvicorn running on http://127.0.0.1:8000`, then open **http://127.0.0.1:8000** in a browser.
If port 8000 is busy, use another one, e.g. `--port 8001` and open http://127.0.0.1:8001.
Stop the website with **Ctrl + C** in the terminal.
(On Windows you can also double-click `code\website\run_website.bat`, which uses port 8000.)

---

## 4. Step-by-step: rebuild the features from the raw dataset (optional)

`data/reference_trials.csv` is already included, so this is only needed to repeat the preprocessing.

1. Download the raw MATLAB files of the dataset (link in section 7) and put all `.mat` files in a folder
   called `data` inside your working folder.
2. **Band-pass filter the EMG** (20-450 Hz, 4th-order Butterworth, `scipy.signal.sosfiltfilt`) and save each
   participant/arm/task as `results/filtered_emg/<participant>_<group>_task<k>.npz` with the array
   `filtered_emg` (12 x samples). *The script for this step is not included in this repository.*
3. **EMG features:** put `code/preprocessing/feature_extraction_and_dataset/extract_emg_features.py`
   in the working folder (next to `data`) and run

   ```
   python extract_emg_features.py
   ```

   Output: `results/emg_features/emg_trial_features.csv` (and the window-level file).
4. **Kinematic features:** put the scripts of `feature_extraction_and_dataset/` in a sub-folder (e.g.
   `notebook/`) of the working folder and run

   ```
   python notebook\extract_kinematic_features_70.py
   ```

   Output: `results/threshold/threshold_70/kinematic_trial_features.csv`.
5. **Combine EMG and kinematics:** open `prepare_model_datasets.py`, change `PROJECT_DIR` at the top to your
   working folder, then run

   ```
   python notebook\prepare_model_datasets.py
   ```

   Output: `results/matched_trials/primary_combined_dataset.csv` - identical to `data/reference_trials.csv`.
6. **Train on your file:**

   ```
   cd code\models
   python scripts\run_research.py --data path\to\primary_combined_dataset.csv
   ```

Some scripts contain the original local project path near the top (`C:\Users\...\Post_Stroke_ML_Project`);
change it to your own folder. The scripts in `code/preprocessing/data_checks/` are optional checks
(50 Hz interference, notch filter effect, metadata, trial completeness).

---

## 5. Main results

Cross-validated balanced accuracy (training people only):

| Mode | LR | RF | SVM | Chosen |
|---|---|---|---|---|
| EMG only | 0.742 | 0.729 | **0.805** | SVM |
| Kinematics only | 0.679 | **0.724** | 0.723 | RF |
| Combined | **0.831** | 0.788 | 0.824 | LR |

Share of trials detected as stroke-like at threshold 0.70:

| Mode | Test patients ST01 + ST08 (60 trials) | Mean over all 45 patient pairs |
|---|---|---|
| **Combined** | **93.3%** (56/60) | **67.1%** |
| EMG only | 68.3% (41/60) | 63.6% |
| Kinematics only | 45.0% (27/60) | 36.7% |

- The test pair was selected after all 45 splits had been evaluated, so the 45-split mean (67.1%) is the
  realistic figure.
- Combined beat kinematics in 40 of 45 splits; against EMG it was higher in 22 and lower in 23 splits,
  so its gain over EMG alone is small and patient-dependent.
- Verdicts (combined): ST01 - T1 Keep (median 0.63), T2-T6 Change; ST08 - all six tasks Change.
- Group statistics (participant as the unit, Mann-Whitney U, Cliff's delta, Benjamini-Hochberg FDR):
  28 features had p < 0.05 and 36 a large effect; only Ch1 (posterior deltoid) mean frequency stayed
  significant (104.7 vs 88.3 Hz, delta = -0.84, q = 0.041).

---

## 6. Requirements

numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0 (models);
matplotlib (preprocessing plots); fastapi, uvicorn, python-multipart (website).
All listed in `requirements.txt`.

---

## 7. Dataset

Lucchetti F. et al., "A Kinematic and EMG Dataset for Upper Limb and Hand Movement Analysis in Post-Stroke
and Healthy Subjects", Scientific Data 12 (2025). https://doi.org/10.1038/s41597-025-06174-3
