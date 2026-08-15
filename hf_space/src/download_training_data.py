from pathlib import Path
import urllib.request
import zipfile

from src.config import RAW_DATA_DIR


# BEA-2019 training data
TRAIN_URL = (
    "https://www.cl.cam.ac.uk/research/nl/bea2019st/"
    "data/wi+locness_v2.1.bea19.train.src"
)

OUTPUT_FILE = RAW_DATA_DIR / "wi_locness_train.src"


def download_file(url: str, output_path: Path):

    print("Downloading training corpus...")
    print(f"URL: {url}")

    try:
        urllib.request.urlretrieve(
            url,
            output_path
        )

    except Exception as error:

        print("\nDownload failed.")
        print(error)

        raise

    print(
        f"\nSaved to: {output_path}"
    )


def main():

    if OUTPUT_FILE.exists():

        print(
            f"Training corpus already exists:"
        )

        print(OUTPUT_FILE)

        return

    download_file(
        TRAIN_URL,
        OUTPUT_FILE
    )


if __name__ == "__main__":
    main()