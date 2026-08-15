from pathlib import Path

from src.config import RAW_DATA_DIR


def inspect_file(file_path, num_lines=20):

    file_path = Path(file_path)

    print("=" * 70)
    print("CORPUS INSPECTION")
    print("=" * 70)

    print(f"File: {file_path}")
    print(f"Exists: {file_path.exists()}")

    if not file_path.exists():
        print("\nFile does not exist.")
        return

    print("\nFirst lines:\n")

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for index, line in enumerate(file):

            print(
                f"{index + 1}: "
                f"{line.rstrip()}"
            )

            if index + 1 >= num_lines:
                break


def main():

    files = list(
        RAW_DATA_DIR.glob("*")
    )

    if not files:

        print(
            "No files found in data/raw/"
        )

        return

    print("Files found:")

    for file in files:
        print(
            f" - {file.name}"
        )

    print("\n")

    # Inspect the first file.
    inspect_file(files[0])


if __name__ == "__main__":
    main()