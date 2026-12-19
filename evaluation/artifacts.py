"""Prepare anonymous pairs, then aggregate blind severity ratings."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil


def assignment():
    indices = list(map(int, Path(__file__).with_name("artifact_indices.txt").read_text().split()))
    seed = 20261107
    random.Random(seed).shuffle(indices)
    for rank, idx in enumerate(indices):
        cfg_first = random.Random(f"{seed}-{idx}").random() < .5
        yield rank, idx, ("cfg", "sfg") if cfg_first else ("sfg", "cfg")


def stage(args):
    args.output.mkdir(parents=True, exist_ok=False)
    for rank, idx, methods in assignment():
        for slot, method in zip("AB", methods):
            source = getattr(args, method) / f"{idx:05d}.png"
            shutil.copyfile(source, args.output / f"r{rank:03d}_{slot}.png")


def report(args):
    ratings = json.loads(args.ratings.read_text())
    counts = Counter()
    for rank, _, methods in assignment():
        observed = {}
        for slot, method in zip("AB", methods):
            severity = ratings[f"r{rank:03d}_{slot}.png"]
            if type(severity) is not int or severity < 0:
                raise ValueError("Expected non-negative integer severities")
            observed[method] = severity >= 2
        counts[observed["cfg"], observed["sfg"]] += 1
    print(json.dumps(dict(total_pairs=sum(counts.values()), cfg_only=counts[True, False],
                          sfg_only=counts[False, True], both=counts[True, True],
                          neither=counts[False, False]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    prepare = sub.add_parser("prepare")
    for name in ("cfg", "sfg", "output"):
        prepare.add_argument(name, type=Path)
    prepare.set_defaults(func=stage)
    score = sub.add_parser("report")
    score.add_argument("ratings", type=Path)
    score.set_defaults(func=report)
    args = parser.parse_args()
    args.func(args)
