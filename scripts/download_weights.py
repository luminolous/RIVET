"""Download the trained weights and the sentence encoder, so that the robot can be used without any training.

The weights (33 MB) go to outputs/runs/ and the encoder (91 MB) to outputs/encoder/. Files that are there already are
kept, and the checksum of every file is checked.
Run from any folder:
python scripts/download_weights.py [--source FOLDER]
With --source, the weights are copied from a local folder instead of Hugging Face.
"""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

from check_tasks import load_config
from record_dataset import REPOSITORY, RUNS
from train_reader import download as download_encoder


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def expected():
    """Files below outputs/runs/ with the checksums that the final tests demanded."""
    weights = load_config("weights")
    return {
        weights["policy"]: load_config("final_test")["sha256"],
        weights["reader"]: load_config("instruction_test")["sha256"]["reader"],
    }


def check(path, wanted):
    if checksum(path) != wanted:
        raise SystemExit(f"{path} is not the tested file; move it away and run this again")


def fetch(name, source):
    """A weights file from a local folder, or from Hugging Face."""
    if source:
        return source / name
    from huggingface_hub import hf_hub_download

    weights = load_config("weights")
    if not weights["repository"]:
        raise SystemExit("configs/weights.yaml names no repository to download from")
    return Path(hf_hub_download(weights["repository"], name, revision=weights["revision"]))


def get_weights(source=None, runs=RUNS):
    for name, wanted in expected().items():
        path = runs / name
        if not path.exists():
            found = fetch(name, source)
            check(found, wanted)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found, path)
        check(path, wanted)
        print(f"ok  {path}")


def main():
    parser = argparse.ArgumentParser(description="Download the trained weights")
    parser.add_argument("--source", type=Path, help="copy the weights from this folder instead")
    args = parser.parse_args()
    get_weights(args.source)
    encoder = download_encoder(load_config("reader")["encoder"]) / "model.safetensors"
    check(encoder, load_config("instruction_test")["sha256"]["encoder"])
    print(f"ok  {encoder.relative_to(REPOSITORY)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
