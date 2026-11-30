
from scipy.io import loadmat
from pathlib import Path
import numpy as np

mat_path = Path("data/ST01.mat")

print("\n========== ST01 DATAULPLEG INSPECTION ==========")

mat = loadmat(mat_path)
s = mat["s"][0, 0]

# Inspect affected-arm data
data = s["DataULpleg"]

print("\nDataULpleg")
print("Type:", type(data))
print("Shape:", np.shape(data))
print("Data type:", getattr(data, "dtype", "Not available"))

def inspect_structure(obj, name, depth=0):
    indent = " " * depth

    print(f"\n{indent}{name}")
    print(f"{indent}Type: {type(obj)}")

    if isinstance(obj, np.ndarray):
        print(f"{indent}Shape: {obj.shape}")
        print(f"{indent}Dtype: {obj.dtype}")

        if obj.dtype.names:
            print(f"{indent}Fields: {obj.dtype.names}")

            for field in obj.dtype.names:
                inspect_structure(
                    obj[field],
                    field,
                    depth + 4
                )

        elif obj.dtype == object and obj.size > 0:
            inspect_structure(
                obj.flat[0],
                "First element",
                depth + 4
            )

# Inspect only a few levels to avoid dumping the entire dataset
inspect_structure(data, "DataULpleg")

print("\n========== INSPECTION COMPLETED ==========")
