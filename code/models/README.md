# Post-stroke project: models, training data and results

This folder holds everything behind the **modes and training/testing tables** of the project:
the Python code that trains and tests the models, the feature data it uses, and the saved results.
It is a stand-alone copy of the research part of the website (no website needed).

It comes in three parts. Extract all three into the **same** folder `PostStroke_Models`:

| Part | Zip | Folder(s) | What it is |
|---|---|---|---|
| 1 | `Part1_Code.zip` | `app/`, `scripts/`, `README.md`, `requirements.txt` | All Python code |
| 2 | `Part2_Data.zip` | `reference_data/` | The feature table the models are trained on |
| 3 | `Part3_Results.zip` | `research_results/` | Saved results, trained models, statistics |

## Folder layout

```
PostStroke_Models/
├─ app/
│  ├─ config.py                 settings: feature names (12 EMG ch × 7, 18 angles × 7), 70% rule
│  └─ research/
│     ├─ ml_pipeline.py         the 3 modes, the 3 algorithms, pipeline (impute → scale → classifier)
│     ├─ missing.py             missing-value filling (same person + task median, then training task median)
│     ├─ stroke_test.py         train/test split, cross-validation, model selection, 0.70 threshold,
│     │                         detection rate, per-task verdicts, group probabilities
│     └─ group_stats.py         healthy vs post-stroke statistics (Mann–Whitney, Cliff's δ, FDR)
├─ scripts/
│  ├─ run_research.py           runs everything once (statistics + models) and saves the results
│  ├─ run_all_splits.py         repeats training/testing for all 45 two-patient test pairs (slow)
│  └─ show_tables.py            prints all tables from the saved results
├─ reference_data/
│  └─ reference_trials.csv      599 trials × (5 id columns + 84 EMG + 126 kinematic features)
└─ research_results/
   ├─ model_results.json        all model results (modes, CV scores, test results, verdicts)
   ├─ all_splits_8_2.json       results of all 45 test pairs
   ├─ group_statistics.csv/.json healthy vs post-stroke statistics per feature
   └─ models/                   trained models: emg.joblib, kin.joblib, combined.joblib,
                                 task_medians.json (training medians for filling)
```

## Which file makes which table

| Table / number | Made by | Saved in |
|---|---|---|
| 3 modes and chosen algorithm (SVM / RF / LR) | `stroke_test.py` (`run`) using `ml_pipeline.py` | `model_results.json` → `modes.<mode>.selected_algorithm` |
| 3×3 balanced-accuracy table (LR / RF / SVM) | `stroke_test.py` (4-fold `StratifiedGroupKFold`) | `modes.<mode>.algorithms.<alg>.cv_bal_acc` |
| Healthy recognised / stroke detected at 0.70 (training CV) | `stroke_test.py` | `modes.<mode>.training_cv` |
| Test detection 93.3 / 68.3 / 45.0 % | `stroke_test.py` | `modes.<mode>.test` |
| Keep / change verdict per task | `stroke_test.py` | `modes.<mode>.patients.<ID>.<task>` |
| All 45 splits (67.1 / 63.6 / 36.7 %) | `run_all_splits.py` | `all_splits_8_2.json` |
| Feature statistics (only Ch1 mean frequency significant) | `group_stats.py` | `group_statistics.csv` |

## How to run (Windows, VS Code terminal)

1. Open the `PostStroke_Models` folder in VS Code and open a terminal (**Terminal → New Terminal**).
2. Install the packages once:
   ```
   python -m pip install -r requirements.txt
   ```
3. Print the tables from the saved results (takes 1 second, changes nothing):
   ```
   python scripts/show_tables.py
   ```
4. Retrain everything from the data and save fresh results (about 30 seconds):
   ```
   python scripts/run_research.py
   ```
5. Optional, slow (about 20 minutes): repeat for all 45 test pairs, then step 4 again so the
   summary is included:
   ```
   python scripts/run_all_splits.py
   python scripts/run_research.py
   ```

Always run the commands from inside the `PostStroke_Models` folder.

## Notes

- Steps 4 and 5 **overwrite** the files in `research_results/`. Keep a copy if you want the originals.
- The test patients (ST01, ST08) are set in `stroke_test.py` (`TEST_PATIENTS`). The threshold 0.70 is
  `FIXED_THRESHOLD` in the same file.
- The trained models (`.joblib`) need the same scikit-learn version to load; see `requirements.txt`.
- Reproduction check: retraining from `reference_trials.csv` in a clean folder gave exactly the saved
  numbers (same chosen algorithms, same 9 cross-validation scores, 93.3 / 68.3 / 45.0 % on the test pair), and
  re-running all 45 splits gave exactly the saved summary (means 67.1 / 63.6 / 36.7 %; 22 / 23 / 40 / 19 split counts).
- `requirements.txt` lists the exact versions used here. If pip cannot install one of them for your Python version,
  install the nearest versions; the scripts work, but the saved `.joblib` models may then need retraining (step 4).
