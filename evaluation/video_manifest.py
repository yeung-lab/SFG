"""Reconstruct the pinned video manifests from VBench 1.0 metadata."""
import argparse
import csv
import json
from pathlib import Path


def manifest(info, split):
    with Path(__file__).with_name("vbench_seeds.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if split != "AB" and row["split"] != split:
                continue
            i = int(row["entry_index"])
            entry = info[i]
            prompt = entry["prompt_en"]
            if Path(prompt).name != prompt or "\\" in prompt:
                raise ValueError(f"Unexpected filename for VBench entry {i}")
            item = dict(prompt=prompt, seed=int(row["seed"]), sample_index=0, suite="vbench1",
                        entry_index=i, entry_indices=[i],
                        dimensions=[d for d in entry["dimension"]
                                    if d not in ("aesthetic_quality", "imaging_quality")],
                        profile="vbench1_sem6half_" + ("" if row["split"] == "A" else "B_") + "lite1",
                        relative_output=prompt + "-0.mp4")
            if entry.get("auxiliary_info"):
                item["auxiliary_info"] = entry["auxiliary_info"]
            yield item


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("info", type=Path)
    p.add_argument("--split", choices=("A", "B", "AB"), default="AB")
    args = p.parse_args()
    for sample in manifest(json.loads(args.info.read_text()), args.split):
        print(json.dumps(sample, sort_keys=True, ensure_ascii=False))
