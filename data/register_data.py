"""
Dataset registration for the Visit with Us wellness tourism project.

Validates that data/tourism.csv has the schema the rest of the pipeline
expects, then prints a summary. Exits non-zero if validation fails, so the
GitHub Actions job stops before any downstream step wastes time.
"""

import os
import sys

import pandas as pd

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tourism.csv")

EXPECTED_COLUMNS = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "DurationOfPitch",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "ProductPitched",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome",
]

TARGET = "ProdTaken"


def main() -> int:
    if not os.path.exists(DATA_PATH):
        print(f"FAIL: dataset not found at {DATA_PATH}")
        return 1

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {DATA_PATH}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns\n")

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        print("FAIL: expected columns are missing: " + ", ".join(missing))
        return 1
    print(f"Schema check passed. All {len(EXPECTED_COLUMNS)} expected columns present.")

    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        print(f"Note: extra columns will be dropped in preparation: {', '.join(extra)}")

    print("\nColumn types")
    print(df[EXPECTED_COLUMNS].dtypes.to_string())

    nulls = df.isna().sum()
    nulls = nulls[nulls > 0]
    print("\nMissing values")
    print(nulls.to_string() if len(nulls) else "None")

    print("\nTarget distribution (ProdTaken)")
    counts = df[TARGET].value_counts().sort_index()
    shares = df[TARGET].value_counts(normalize=True).sort_index()
    for value in counts.index:
        print(f"  {value}: {counts[value]:>5,} ({shares[value]:.1%})")

    print("\nNumeric summary")
    print(df.describe().round(2).to_string())

    duplicate_ids = int(df["CustomerID"].duplicated().sum())
    print(f"\nDuplicate CustomerIDs: {duplicate_ids}")

    print("\nDataset registered successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
