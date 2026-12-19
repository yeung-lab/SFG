"""Pair official GenEval JSONL rows by prompt and sample, not file order."""
import argparse
import json
from pathlib import Path
from collections import defaultdict


def read(path):
    rows = {}
    for line in path.read_text().splitlines():
        obj = json.loads(line)
        f = Path(obj["filename"])
        key = (int(f.parents[1].name), int(f.stem))
        if key in rows or not isinstance(obj["correct"], bool):
            raise ValueError(f"Duplicate sample or non-boolean verdict: {key}")
        rows[key] = (obj["tag"], obj["prompt"], obj["correct"])
    return rows


def compare(base, method, metadata, repeats):
    expected = {(i, s) for i in range(len(metadata)) for s in range(repeats)}
    if not expected or base.keys() != expected or method.keys() != expected:
        raise ValueError("Paired inputs must cover exactly the full manifest")
    counts = defaultdict(lambda: [0] * 4)
    for key in sorted(expected):
        item = metadata[key[0]]
        tag = item["tag"]
        if not (base[key][:2] == method[key][:2] == (tag, item["prompt"])):
            raise ValueError(f"Metadata mismatch: {key}")
        i = 2 * int(base[key][2]) + int(method[key][2])
        counts[tag][i] += 1
        counts["overall"][i] += 1
    result = {}
    for tag, (ff, fp, pf, pp) in counts.items():
        result[tag] = dict(fail_fail=ff, rescued=fp, disrupted=pf, pass_pass=pp,
                           rescue=fp/(ff+fp) if ff+fp else None,
                           disruption=pf/(pf+pp) if pf+pp else None, net=fp-pf)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("method", type=Path)
    p.add_argument("--metadata", type=Path, default=Path(__file__).with_name("eval_metadata.jsonl"))
    p.add_argument("--samples-per-prompt", type=int, default=2)
    args = p.parse_args()
    rows = [json.loads(x) for x in args.metadata.read_text().splitlines()]
    print(json.dumps(compare(read(args.base), read(args.method), rows, args.samples_per_prompt), indent=2))
