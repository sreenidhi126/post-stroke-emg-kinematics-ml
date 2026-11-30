# Preprocessing scripts

These scripts turn the raw MATLAB files of the dataset into the feature table `data/reference_trials.csv`.

- `feature_extraction_and_dataset/extract_emg_features.py` - EMG feature extraction: reads the band-pass
  filtered EMG (`results/filtered_emg/<participant>_<group>_task<k>.npz`), cuts each trial with the Start/End
  events (event index x 8 = EMG sample, because events are in kinematic frames), splits it into 250-sample
  windows with a 125-sample step, computes 7 features per channel per window and averages them per trial.
- `feature_extraction_and_dataset/` - kinematic feature extraction (`extract_kinematic_features_70.py` is the
  version used: 70% valid-sample rule), missing-value and threshold studies, duplicate audit, trial matching,
  and `prepare_model_datasets.py`, which builds the combined EMG + kinematic table.
- `data_checks/` - 50 Hz interference check, raw EMG export for the website, checks of the EMG metadata, frequency response, notch-filter effect, feature extraction,
  kinematic quality and trial completeness.

EMG processing: 4th-order Butterworth band-pass 20-450 Hz applied with `scipy.signal.sosfiltfilt` (zero phase),
no 50 Hz notch, 250-sample windows with 125-sample step, 7 features per window averaged over the trial.

Note: the scripts contain the local project folder path at the top (e.g. `C:\Users\...\Post_Stroke_ML_Project`).
Change it to the folder where you saved the raw dataset before running them.

Note on "skipped windows": the extraction reports 1 skipped window in 892 of the 897 extracted trials. This is
the leftover piece at the end of each trial that is shorter than one 250-sample window (the count uses a
rounded-up number of windows). The window files show no missing window inside any trial (window numbers run 1, 2, 3 ... without gaps), so the skipped count is not caused by bad EMG values.
