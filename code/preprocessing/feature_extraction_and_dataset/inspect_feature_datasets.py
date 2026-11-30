
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(
    r"C:\Users\saisr\OneDrive\Desktop\Codes\vscode\Post_Stroke_ML_Project"
)

emg_file = (
    PROJECT_DIR / "results" / "emg_features"
    / "emg_trial_features.csv"
)

kinematic_file = (
    PROJECT_DIR / "results" / "kinematic_features"
    / "kinematic_trial_features_no_angle19.csv"
)

datasets = {
    "EMG": emg_file,
    "KINEMATIC": kinematic_file
}

for name, file_path in datasets.items():

    print("\n" + "=" * 70)
    print(name, "DATASET")
    print("=" * 70)

    if not file_path.exists():
        print("File not found:", file_path)
        continue

    df = pd.read_csv(file_path)

    print("\nDataset shape:", df.shape)

    print("\nColumn names:")
    for column in df.columns:
        print(column)

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nFirst five rows:")
    print(df.head().to_string())

    print("\nPotential identification columns:")

    for column in df.columns:
        if any(word in column.lower() for word in [
            "participant", "subject", "group",
            "collection", "task", "trial", "id"
        ]):
            print(f"\n{column}")
            print(df[column].head(10).tolist())

    print("\nDuplicate rows:", df.duplicated().sum())

print("\nFeature dataset inspection completed.")
