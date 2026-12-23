#!/usr/bin/env python3
"""Write T2V/I2V samples for a user-supplied prompt; no benchmark dataset is bundled."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--reference-image", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-prompt", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("manifest.jsonl"))
    args = parser.parse_args()
    if args.samples_per_prompt < 1:
        parser.error("--samples-per-prompt must be >= 1")
    row = dict(prompt=args.prompt)
    if args.reference_image:
        path = args.reference_image.resolve()
        row.update(reference_image=str(path), reference_image_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        for index in range(args.samples_per_prompt):
            sample = dict(row, seed=args.seed + index, relative_output=f"sample-{index}.mp4")
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
