"""Train the network that reads English sentences into commands. Runs on the CPU in about 12 minutes.

It learns from the training sentences of configs/language.yaml and is measured on the validation sentences. The
held-back sentences are never used here. The sentence encoder is downloaded once (91 MB) if it is missing.
Run from any folder:
python scripts/train_reader.py [--name reader] [--vectors sentence|words|both] [--seed 0] [--new-combinations]
With --new-combinations, some pairs of object and bin are left out of the training and tested afterwards.
"""

import argparse
import csv
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch

from check_tasks import load_config
from record_dataset import REPOSITORY
from rivet.language import SentenceBook
from rivet.language.encoder import VECTORS, SentenceEncoder
from rivet.language.keywords import KeywordMatcher
from rivet.language.reader import load_reader
from rivet.language.training import mean_share, score, train_reader
from rivet.tasks import load_layout
from train_policy import RUNS

ENCODER_FILES = ("*.json", "1_Pooling/*", "model.safetensors", "vocab.txt", "README.md")


def download(settings):
    """Get the encoder in the version of the config, unless it is there already."""
    folder = REPOSITORY / settings["folder"]
    if not (folder / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        snapshot_download(
            settings["name"], revision=settings["revision"], local_dir=folder, allow_patterns=list(ENCODER_FILES)
        )
    return folder


def show(name, scores):
    widths = {"tidy one kind": 15}
    parts = "".join(f"{f'{right}/{total}':>{widths.get(group, 12)}}" for group, (right, total) in scores.items())
    print(f"{name:<26}{parts}{100 * mean_share(scores):>9.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Train the reader")
    parser.add_argument("--name", default="reader", help="run folder in outputs/runs/")
    parser.add_argument("--vectors", choices=VECTORS, help="default from the config")
    parser.add_argument("--seed", type=int, help="default from the config")
    parser.add_argument("--new-combinations", action="store_true", help="leave pairs out and test them")
    args = parser.parse_args()
    config, language, layout = load_config("reader"), load_config("language"), load_layout(load_config("tasks"))
    config["vectors"] = args.vectors or config["vectors"]
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    book = SentenceBook(language, layout)
    encoder, started = SentenceEncoder(download(config["encoder"])), time.monotonic()
    pairs = book.new_combinations() if args.new_combinations else []

    network, log = train_reader(
        config, book.sentences("training", without=pairs), language["around"], encoder, layout
    )
    folder = RUNS / args.name
    folder.mkdir(parents=True, exist_ok=True)
    state = {"network": network.state_dict(), "width": config["width"], "vectors": config["vectors"]}
    state["networks"] = config["training"]["networks"]
    state |= {"revision": config["encoder"]["revision"], "left_out": pairs}
    state |= {"words": sorted(book.words()), "name_words": sorted(book.name_words())}
    torch.save(state, folder / "reader.pt")
    with (folder / "training.csv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([("network", "step", "loss"), *log])

    reader = load_reader(folder / "reader.pt", config, REPOSITORY, layout)
    matcher = KeywordMatcher(config["keywords"], language, layout)
    parameters = sum(values.numel() for values in network.parameters())
    print(
        f"{args.name}: {config['vectors']}, {parameters:,} parameters, seed {config['training']['seed']}, "
        f"last loss {log[-1][-1]:.4f}, {time.monotonic() - started:.0f} s\n"
    )
    print(f"{'validation':<26}{'fetch':>12}{'sort':>12}{'tidy':>12}{'tidy one kind':>15}{'refuse':>12}{'mean':>10}")
    validation = book.sentences("validation")
    texts, results = [i.text for i in validation], {}
    readings = reader.read(texts)
    results["reader"] = score(validation, [r.command for r in readings])
    results["keywords"] = score(validation, [matcher.read(reader.corrected(text)) for text in texts])
    for name, scores in results.items():
        show(name, scores)
    contrast = book.contrast_pairs("validation")
    methods = {
        "reader": lambda texts: [reading.command for reading in reader.read(texts)],
        "keywords": lambda texts: [matcher.read(reader.corrected(text)) for text in texts],
    }
    for name, read in methods.items():
        both = [read([i.text for i in side]) for side in zip(*contrast)]
        right = sum(a == p.command and b == q.command for (p, q), a, b in zip(contrast, *both))
        results[f"{name}, pairs"] = right, len(contrast)
        print(f"{name}: {right} of {len(contrast)} contrast pairs right")
    for kind, place in pairs:
        group = [i for i in validation if i.command and (i.command.kind, i.command.place) == (kind, place)]
        right = sum(r.command == i.command for r, i in zip(reader.read([i.text for i in group]), group))
        results[f"{kind} {place}"] = right, len(group)
        print(f"never seen together: {kind} and {place}: {right} of {len(group)} right")
    about = {"config": config, "parameters": parameters, "left_out": pairs, "validation": results}
    (folder / "run.json").write_text(json.dumps(about, indent=2), encoding="utf-8")
    with (folder / "validation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("sentence", "command", "read", "best", "confidence"))
        for i, r in zip(validation, readings):
            writer.writerow((i.text, i.command, r.command, r.best, f"{r.confidence:.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
