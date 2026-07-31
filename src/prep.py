"""
Data preparation: clean the raw dataset and produce stratified train/test
splits for the training job.

Run from the repository root:  python src/prep.py
"""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RAW_PATH = os.path.join(DATA_DIR, "tourism.csv")

TARGET = "ProdTaken"

# CustomerID is an identifier with no signal. ProductPitched is perfectly
# collinear with Designation (Executive/Basic, Manager/Deluxe, and so on), so
# keeping both would split the feature importance across two copies of the
# same variable. Designation is kept because it is known before contact.
DROP_COLUMNS = ["Unnamed: 0", "CustomerID", "ProductPitched"]

TEST_SIZE = 0.2
RANDOM_STATE = 42


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unused columns and fix known data-entry problems."""
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    # 155 rows record gender as "Fe Male" rather than "Female".
    df["Gender"] = df["Gender"].replace("Fe Male", "Female")

    # Guard against duplicated records slipping in on a data refresh.
    before = len(df)
    df = df.drop_duplicates()
    if len(df) < before:
        print(f"Removed {before - len(df)} duplicate rows")

    return df


def main() -> None:
    df = pd.read_csv(RAW_PATH)
    print(f"Raw data: {df.shape[0]:,} rows x {df.shape[1]} columns")

    df = clean(df)
    print(f"Cleaned data: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Dropped columns: {', '.join(DROP_COLUMNS)}")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Stratify: only ~19% of customers buy, so an unstratified split would
    # leave train and test with noticeably different class balance.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_train.to_csv(os.path.join(DATA_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(DATA_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(DATA_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(DATA_DIR, "y_test.csv"), index=False)

    print(f"\nTrain: {len(X_train):,} rows, positive rate {y_train.mean():.1%}")
    print(f"Test:  {len(X_test):,} rows, positive rate {y_test.mean():.1%}")
    print(f"\nSaved four split files to {DATA_DIR}")


if __name__ == "__main__":
    main()
