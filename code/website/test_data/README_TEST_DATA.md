# Test data (v12)

Every CSV here is a complete, preprocessed feature file (84 EMG + 126 kinematic features per trial). Upload **any one of
them** on its own: the website checks it and opens the **Task verdicts** page straight away.

| File | What it is | Rows |
|---|---|---|
| `stroke_test_patients_preprocessed.csv` | Both stroke test patients (ST01, ST08); pick the patient at the top of the verdict page | 60 |
| `ST01_preprocessed.csv` | Stroke test patient ST01 only | 30 |
| `ST08_preprocessed.csv` | Stroke test patient ST08 only | 30 |
| `synthetic_two_sessions/DEMO_*_two_sessions_SYNTHETIC.csv` | **Not real data.** Session 1 = a test patient's real trials, session 2 = artificially shifted copy, to show the before/after display | 60 each |

The real files are exactly the project's preprocessed values (missing values left as they are). ST01 and ST08 were never
used to train the models (training = 10 healthy + 8 stroke patients). The test pair was chosen by the project from the 45
possible 8/2 splits; all 45 are reported on the website.

ST01 has missing values: Small-cube (1 trial, filled from ST01's other Small-cube trials) and Hand-to-head (scapula/shoulder
angles missing in all 5 trials, filled with the training median for Hand-to-head). Those verdicts are marked `*`.

## Expected result (combined model, fixed 70% threshold)

| Patient | T1 Ball | T2 Big cube | T3 Small cube | T4 Hand-to-mouth | T5 Hand-to-head | T6 Pron–sup |
|---|---|---|---|---|---|---|
| ST01 | Working | Change | Change * | Change | Change * | Change |
| ST08 | Change | Change | Change | Change | Change | Change |

These are the model's outputs, not ground truth. The combined model calls almost every trial of these two patients
stroke-like, so nearly every task shows "Change".

Synthetic files (verdict in session 2, change since session 1):

| File | T1 | T2 | T3 | T4 | T5 | T6 |
|---|---|---|---|---|---|---|
| DEMO_ST01 | Change (↑ further) | Change (= same) | Working (↓ closer) | Change (= same) | Change (= same) | Change (= same) |
| DEMO_ST08 | Working (↓ closer) | Working (↓ closer) | Working (↓ closer) | Change (= same) | Change (= same) | Change (= same) |

## How to test

1. Open the website (http://127.0.0.1:8001).
2. **Upload dataset** → choose one CSV → **Upload and validate**.
3. The **Task verdicts** page opens with the result.
