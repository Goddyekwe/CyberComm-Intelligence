
from pathlib import Path
import gc
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_FILE = (
    PROJECT_ROOT / "data" / "processed" /
    "CIC_IDS2017_Cleaned.csv"
)

FEATURE_FILE = (
    PROJECT_ROOT / "models" / "model_features.pkl"
)

OUTPUT_ROOT = PROJECT_ROOT / "data" / "public_test"

# Dataset sizes available to reviewers.
DATASET_OPTIONS = {
    "quick_test": 10_000,
    "standard_test": 50_000,
    "extended_test": 100_000,
    "full_test": 200_000
}

CHUNK_SIZE = 25_000
RANDOM_STATE = 42


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_status(message):
    print(f"\n[CyberComm] {message}")


def save_dataset_chunks(data, output_dir):

    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove previous generated Parquet chunks only.
    for old_file in output_dir.glob("part_*.parquet"):
        old_file.unlink()

    chunk_information = []

    for start in range(0, len(data), CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, len(data))

        chunk = data.iloc[start:end]

        filename = f"part_{len(chunk_information) + 1:03d}.parquet"

        filepath = output_dir / filename

        chunk.to_parquet(
            filepath,
            engine="pyarrow",
            compression="zstd",
            index=False
        )

        chunk_information.append({
            "filename": filename,
            "records": len(chunk),
            "size_mb": round(filepath.stat().st_size / (1024 ** 2), 2)
        })

        print(
            f"    Saved {filename}: "
            f"{len(chunk):,} records"
        )

    return chunk_information


def get_label_distribution(data):

    original_labels = (
        data["Label"]
        .value_counts()
        .to_dict()
    )

    binary_labels = (
        data["Binary_Label"]
        .value_counts()
        .to_dict()
    )

    return {
        "original_attack_labels": {
            str(k): int(v)
            for k, v in original_labels.items()
        },
        "binary_labels": {
            str(k): int(v)
            for k, v in binary_labels.items()
        }
    }


# ============================================================
# VALIDATE INPUT FILES
# ============================================================

print_status("Starting dataset preparation...")

if not SOURCE_FILE.exists():
    raise FileNotFoundError(
        f"Cleaned dataset not found: {SOURCE_FILE}"
    )

if not FEATURE_FILE.exists():
    raise FileNotFoundError(
        f"Model feature file not found: {FEATURE_FILE}"
    )

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD MODEL FEATURES
# ============================================================

print_status("Loading the trained model's feature list...")

features = joblib.load(FEATURE_FILE)

if len(features) != 78:
    raise ValueError(
        f"Expected 78 model features, found {len(features)}."
    )


# ============================================================
# LOAD CLEANED DATASET
# ============================================================

print_status("Loading the cleaned CIC-IDS2017 dataset...")

df = pd.read_csv(
    SOURCE_FILE,
    low_memory=False
)

df.columns = df.columns.astype(str).str.strip()

print(f"Records loaded: {len(df):,}")
print(f"Columns detected: {len(df.columns)}")

if "Label" not in df.columns:
    raise ValueError("The original Label column is missing.")

missing_features = [
    feature for feature in features
    if feature not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

# Preserve the original labels.
df["Label"] = df["Label"].astype(str).str.strip()

# Recreate the binary classification target.
# BENIGN = 0; all other original labels = 1.
df["Binary_Label"] = (
    df["Label"].str.upper() != "BENIGN"
).astype("int8")

print("\nOriginal label distribution:")
print(df["Label"].value_counts())

print("\nBinary label distribution:")
print(df["Binary_Label"].value_counts())


# ============================================================
# RECREATE THE ORIGINAL GROUP-AWARE SPLIT
# ============================================================

print_status(
    "Recreating the original group-aware 80/20 split..."
)

# The group fingerprint uses exactly the 78 model features.
# Identical feature vectors remain in the same partition.

feature_frame = df[features]

groups = pd.util.hash_pandas_object(
    feature_frame,
    index=False
).to_numpy()

del feature_frame
gc.collect()

y = df["Binary_Label"].to_numpy()

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

# GroupShuffleSplit uses the length of X and the group
# assignments to create the split. A small dummy array avoids
# creating another copy of the entire feature matrix.

dummy_X = np.empty(len(df), dtype=np.uint8)

train_idx, test_idx = next(
    splitter.split(
        dummy_X,
        y,
        groups=groups
    )
)

del dummy_X, groups, y
gc.collect()

print(f"Training partition: {len(train_idx):,}")
print(f"Testing partition:  {len(test_idx):,}")


# ============================================================
# VERIFY AVAILABLE TEST RECORDS
# ============================================================

MAX_RECORDS = max(DATASET_OPTIONS.values())

if len(test_idx) < MAX_RECORDS:
    raise ValueError(
        f"Only {len(test_idx):,} held-out records are available. "
        f"The requested Full Test needs {MAX_RECORDS:,}."
    )


# ============================================================
# CREATE A RANDOMISED HELD-OUT TEST DATASET
# ============================================================

print_status(
    "Selecting 200,000 records from the held-out test partition..."
)

# All four reviewer options will be nested subsets of this
# same independent 200,000-record sample.

full_test = (
    df.iloc[test_idx]
    .sample(
        n=MAX_RECORDS,
        random_state=RANDOM_STATE
    )
    .reset_index(drop=True)
)

del df, train_idx, test_idx
gc.collect()

print(f"Prepared held-out records: {len(full_test):,}")


# ============================================================
# GENERATE REVIEWER DATASETS
# ============================================================

manifest = {
    "project": "CyberComm Intelligence",
    "dataset": "CIC-IDS2017",
    "classification": {
        "BENIGN": 0,
        "ATTACK": 1
    },
    "features": features,
    "feature_count": len(features),
    "ground_truth_column": "Binary_Label",
    "original_label_column": "Label",
    "split_method": "GroupShuffleSplit",
    "test_size": 0.20,
    "random_state": RANDOM_STATE,
    "maximum_test_records": MAX_RECORDS,
    "chunk_size": CHUNK_SIZE,
    "storage_format": "Parquet",
    "compression": "Zstandard",
    "datasets": {}
}


for dataset_name, record_count in DATASET_OPTIONS.items():

    print_status(
        f"Preparing {dataset_name}: {record_count:,} records"
    )

    dataset = full_test.iloc[:record_count]

    output_dir = OUTPUT_ROOT / dataset_name

    chunks = save_dataset_chunks(
        dataset,
        output_dir
    )

    distribution = get_label_distribution(dataset)

    manifest["datasets"][dataset_name] = {
        "records": record_count,
        "folder": dataset_name,
        "chunks": chunks,
        "label_distribution": distribution
    }

    # Create a simple description inside each dataset folder.
    readme = f"""
CYBERCOMM INTELLIGENCE
======================

Dataset: CIC-IDS2017
Dataset option: {dataset_name}
Number of records: {record_count:,}

Format: Compressed Parquet
Compression: Zstandard

Model:
Random Forest Classifier

Classification:
BENIGN = 0
ATTACK = 1

Ground-truth column: Binary_Label
Original label column: Label

The 78 model input features are preserved.
The original Label column is retained for analysis.

These records belong to the held-out test partition.
They must not be used for model training.
"""

    (output_dir / "README.txt").write_text(
        readme.strip(),
        encoding="utf-8"
    )

    print(
        f"Completed {dataset_name}: "
        f"{record_count:,} records"
    )


# ============================================================
# SAVE DATASET MANIFEST
# ============================================================

print_status("Saving dataset manifest...")

manifest_path = OUTPUT_ROOT / "dataset_manifest.json"

with open(manifest_path, "w", encoding="utf-8") as file:
    json.dump(
        manifest,
        file,
        indent=4
    )

# Save a general README for the complete test dataset collection.
general_readme = """
CYBERCOMM INTELLIGENCE
PUBLIC TEST DATASETS
====================

These datasets are prepared for testing the CyberComm
Intelligence network intrusion detection application.

Available options:

1. Quick Test       - 10,000 records
2. Standard Test    - 50,000 records
3. Extended Test    - 100,000 records
4. Full Test        - 200,000 records

All datasets are derived from the held-out CIC-IDS2017
test partition using a group-aware split.

Storage format: Parquet
Compression: Zstandard
Chunk size: 25,000 records

Original attack labels are retained.
Binary_Label is provided for model evaluation.

See dataset_manifest.json for detailed information.
"""

(OUTPUT_ROOT / "README.txt").write_text(
    general_readme.strip(),
    encoding="utf-8"
)


# ============================================================
# COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("CYBERCOMM INTELLIGENCE - DATASET PREPARATION COMPLETE")
print("=" * 60)

for name, information in manifest["datasets"].items():

    total_size = sum(
        chunk["size_mb"]
        for chunk in information["chunks"]
    )

    print(
        f"{name:20s} "
        f"{information['records']:>10,} records "
        f"{total_size:>10.2f} MB"
    )

print("\nOutput directory:")
print(OUTPUT_ROOT)

print("\nManifest:")
print(manifest_path)

print("\nAll reviewer datasets have been generated successfully.")
