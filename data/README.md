# Data

## Original dataset (not included - download it from the source)

Lucchetti F., Bailo G., Cabinio M., Marzegan A., Nuara A., Rossetto F., Squartecchia S., Carpinella I., Ferrarin M., Lencioni T.
"A Kinematic and EMG Dataset for Upper Limb and Hand Movement Analysis in Post-Stroke and Healthy Subjects", *Scientific Data*, vol. 12, 2025.
DOI / link: https://doi.org/10.1038/s41597-025-06174-3
(the download location of the raw MATLAB files is given in the paper's Data Records section)

- 10 healthy subjects (HS01-HS10, 24-73 years): dominant arm (`DataULdom`) used
- 10 post-stroke subjects (ST01-ST10, 62-82 years): affected arm (`DataULpleg`) used
- Tasks used: T1 ball grasp, T2 big cube, T3 small cube, T4 hand-to-mouth, T5 hand-to-head, T6 pronation-supination
- EMG: 12 muscles at 1000 Hz; kinematics: 19 joint angles (Angle 19 excluded)

## Included file

`reference_trials.csv` (599 rows x 215 columns): the feature table produced by our preprocessing,
one row per trial. All models and results in this repository are computed from this file.

| Column(s) | Meaning |
|---|---|
| ParticipantID, GroupCollection, TaskIndex, TrialID | which person, arm, task and repetition |
| Target | 0 = healthy, 1 = post-stroke |
| Ch1_RMS ... Ch12_MedianFrequency | 84 EMG features (12 muscles x 7 features) |
| Angle1_Mean ... Angle18_RMS | 126 kinematic features (18 angles x 7 features) |

Empty kinematic cells are values removed by the 70% valid-sample rule; the model code fills them
(same person and task first, otherwise the training-set task median).

## Per-participant preprocessed data (`per_participant/`)

One folder per participant (HS01-HS10 healthy, dominant arm; ST01-ST10 post-stroke, affected arm).
Each folder has three files:

| File | One row per | Contents |
|---|---|---|
| `<ID>_trial_features.csv` | trial | the 210 features used by the models (same rows as `reference_trials.csv`) |
| `<ID>_emg_window_features.csv` | 250-sample EMG window | the 7 features of each of the 12 channels for every window; the trial value is the mean of its windows |
| `<ID>_kinematic_quality.csv` | trial x joint angle | valid samples, total samples and valid fraction; an angle is used only if at least 70% of its samples are valid (Angle 19 is listed but not used) |

`participants_summary.csv` lists trials, EMG windows and missing kinematic values per participant
(599 trials and 385 missing kinematic values in total; HS06 has 29 trials).

The raw MATLAB recordings and the band-pass filtered EMG signals are not included (about 1.5 GB);
download the raw data from the link above and rerun the scripts in `code/preprocessing/`.
