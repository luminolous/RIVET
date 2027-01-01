"""Put everything for the Hugging Face page into one folder: weights, model card and license. Nothing is uploaded.

Run from any folder:
python scripts/prepare_weights.py [--out outputs/huggingface]
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch

from check_tasks import load_config
from download_weights import check, expected
from record_dataset import REPOSITORY, RUNS
from rivet.policy.results import ResultsPage


def count_parameters(path):
    """All trained numbers in a file, with those of the camera networks."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    parts = [state.get("average") or state["network"], *(f["model"] for f in state.get("finders", {}).values())]
    return sum(values.numel() for part in parts for values in part.values())


def weight_rows():
    names = {load_config("weights")[key]: text for key, text in (("policy", "Policy"), ("reader", "Sentence reader"))}
    return "\n".join(
        f"| `{name}` | {names[name]} | {count_parameters(RUNS / name) / 1e6:.1f} M | `{wanted}` |"
        for name, wanted in expected().items()
    )


def main():
    parser = argparse.ArgumentParser(description="Prepare the folder for Hugging Face")
    parser.add_argument("--out", type=Path, default=REPOSITORY / "outputs" / "huggingface")
    args = parser.parse_args()
    for name, wanted in expected().items():
        check(RUNS / name, wanted)
        (args.out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RUNS / name, args.out / name)
    template = (REPOSITORY / "docs" / "model_card.template.md").read_text(encoding="utf-8")
    card = ResultsPage(REPOSITORY).write(template.replace("{{weight_rows}}", weight_rows()))
    (args.out / "README.md").write_text(card, encoding="utf-8", newline="\n")
    shutil.copyfile(REPOSITORY / "LICENSE", args.out / "LICENSE")
    for path in sorted(p for p in args.out.rglob("*") if p.is_file()):
        print(f"{path.stat().st_size / 1e6:7.2f} MB  {path.relative_to(args.out).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
