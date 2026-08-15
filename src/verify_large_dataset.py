from pathlib import Path
import pandas as pd


# CONFIGURATION

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "large_gec"

TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEST_FILE = DATA_DIR / "test.csv"

EXPECTED_TRAIN = 80_000
EXPECTED_VALIDATION = 10_000
EXPECTED_TEST = 10_000
EXPECTED_TOTAL = 100_000


# HELPERS

def load_split(path: Path, name: str):
    print(f"\nLoading {name}:")
    print(f"  {path}")

    if not path.exists():
        print(f"  FILE NOT FOUND")
        return None

    df = pd.read_csv(path)

    print(f"  Rows: {len(df):,}")
    print(f"  Columns: {list(df.columns)}")

    return df


def inspect_split(df, name: str):
    if df is None:
        return

    print(f"\n{name} inspection:")

    # Check required columns
    required_columns = {"input", "target"}

    missing = required_columns - set(df.columns)

    if missing:
        print(f"  Missing columns: {missing}")
    else:
        print("  ✓ Required columns present")

    # Missing values
    missing_input = df["input"].isna().sum()
    missing_target = df["target"].isna().sum()

    print(f"  Missing input values:  {missing_input:,}")
    print(f"  Missing target values: {missing_target:,}")

    # Empty strings
    empty_input = (df["input"].astype(str).str.strip() == "").sum()
    empty_target = (df["target"].astype(str).str.strip() == "").sum()

    print(f"  Empty input values:    {empty_input:,}")
    print(f"  Empty target values:   {empty_target:,}")

    # Duplicate pairs
    duplicates = df.duplicated(
        subset=["input", "target"]
    ).sum()

    print(f"  Duplicate pairs:       {duplicates:,}")


# MAIN

def main():

    print("=" * 70)
    print("LARGE GEC DATASET VERIFICATION")
    print("=" * 70)

    print(f"\nDataset directory:")
    print(DATA_DIR)

    if not DATA_DIR.exists():
        print("\nDataset directory does not exist.")
        print("Run build_large_dataset.py first.")
        return

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    train_df = load_split(
        TRAIN_FILE,
        "TRAINING DATASET"
    )

    validation_df = load_split(
        VALIDATION_FILE,
        "VALIDATION DATASET"
    )

    test_df = load_split(
        TEST_FILE,
        "TEST DATASET"
    )

    # --------------------------------------------------------
    # CHECK FILE EXISTENCE
    # --------------------------------------------------------

    if (
        train_df is None
        or validation_df is None
        or test_df is None
    ):
        print("\nDataset verification failed.")
        print("One or more split files are missing.")
        return

    # --------------------------------------------------------
    # COUNTS
    # --------------------------------------------------------

    train_count = len(train_df)
    validation_count = len(validation_df)
    test_count = len(test_df)

    total_count = (
        train_count
        + validation_count
        + test_count
    )

    print("\n" + "=" * 70)
    print("DATASET COUNTS")
    print("=" * 70)

    print(f"Train:       {train_count:,}")
    print(f"Validation:  {validation_count:,}")
    print(f"Test:        {test_count:,}")
    print("-" * 70)
    print(f"Total:       {total_count:,}")

    # --------------------------------------------------------
    # EXPECTED COUNTS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EXPECTED COUNTS")
    print("=" * 70)

    train_ok = train_count == EXPECTED_TRAIN
    validation_ok = validation_count == EXPECTED_VALIDATION
    test_ok = test_count == EXPECTED_TEST
    total_ok = total_count == EXPECTED_TOTAL

    print(
        f"Train:       {'True' if train_ok else 'False'} "
        f"{train_count:,} / {EXPECTED_TRAIN:,}"
    )

    print(
        f"Validation:  {'True' if validation_ok else 'False'} "
        f"{validation_count:,} / {EXPECTED_VALIDATION:,}"
    )

    print(
        f"Test:        {'True' if test_ok else 'False'} "
        f"{test_count:,} / {EXPECTED_TEST:,}"
    )

    print(
        f"Total:       {'True' if total_ok else 'False'} "
        f"{total_count:,} / {EXPECTED_TOTAL:,}"
    )

    # --------------------------------------------------------
    # INSPECTION
    # --------------------------------------------------------

    inspect_split(
        train_df,
        "TRAIN"
    )

    inspect_split(
        validation_df,
        "VALIDATION"
    )

    inspect_split(
        test_df,
        "TEST"
    )

    # --------------------------------------------------------
    # OVERLAP CHECK
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TRAIN / VALIDATION / TEST OVERLAP CHECK")
    print("=" * 70)

    train_pairs = set(
        zip(
            train_df["input"],
            train_df["target"]
        )
    )

    validation_pairs = set(
        zip(
            validation_df["input"],
            validation_df["target"]
        )
    )

    test_pairs = set(
        zip(
            test_df["input"],
            test_df["target"]
        )
    )

    train_validation_overlap = (
        train_pairs & validation_pairs
    )

    train_test_overlap = (
        train_pairs & test_pairs
    )

    validation_test_overlap = (
        validation_pairs & test_pairs
    )

    print(
        f"Train ↔ Validation: "
        f"{len(train_validation_overlap):,}"
    )

    print(
        f"Train ↔ Test:       "
        f"{len(train_test_overlap):,}"
    )

    print(
        f"Validation ↔ Test:  "
        f"{len(validation_test_overlap):,}"
    )

    overlap_ok = (
        len(train_validation_overlap) == 0
        and len(train_test_overlap) == 0
        and len(validation_test_overlap) == 0
    )

    # --------------------------------------------------------
    # SAMPLE DATA
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SAMPLE TRAINING EXAMPLES")
    print("=" * 70)

    for i, row in train_df.head(5).iterrows():

        print(f"\nExample {i + 1}")

        print("Input:")
        print(row["input"])

        print("Target:")
        print(row["target"])

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    all_ok = (
        train_ok
        and validation_ok
        and test_ok
        and total_ok
        and overlap_ok
    )

    print("\n" + "=" * 70)

    if all_ok:

        print("DATASET VERIFICATION PASSED")
        print("=" * 70)

        print("\nYour dataset is ready for training.")

        print("\nFinal dataset:")
        print("  Train:       80,000")
        print("  Validation:  10,000")
        print("  Test:        10,000")
        print("  Total:       100,000")

        print(
            "\nNext step:"
            "\n  Update src/train.py to use these "
            "local dataset splits."
        )

    else:

        print("DATASET VERIFICATION FAILED")
        print("=" * 70)

        print(
            "\nDo NOT start full training yet."
        )

        print(
            "We need to fix the dataset generation "
            "or split configuration first."
        )


if __name__ == "__main__":
    main()