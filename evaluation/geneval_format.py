#!/usr/bin/env python3
import argparse
import json
import os
import shutil
from pathlib import Path


def load_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "prompt" not in row:
                raise KeyError(f"missing prompt in {path}:{line_number}")
            rows.append(row)
    return rows


def load_map(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise TypeError(f"GenEval map missing entries list: {path}")
    return data


def image_path_for_index(img_dir, index):
    img_dir = Path(img_dir)
    for candidate in (
        img_dir / f"{index:05d}.png",
        img_dir / f"{index:06d}.png",
        img_dir / f"{index}.png",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"missing flat PNG for index {index} in {img_dir}")


def sanitize_metric_tag(value):
    value = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in value).strip("_") or "unknown"


def prepare_prompts(args):
    rows = load_jsonl(args.metadata_jsonl)
    if args.limit_prompts:
        rows = rows[: args.limit_prompts]
    if not rows:
        raise RuntimeError(f"no GenEval prompts found in {args.metadata_jsonl}")

    output_prompts = Path(args.output_prompts)
    output_map = Path(args.output_map)
    output_prompts.parent.mkdir(parents=True, exist_ok=True)
    output_map.parent.mkdir(parents=True, exist_ok=True)

    entries = []
    align_rows = []
    with output_prompts.open("w", encoding="utf-8") as prompt_handle:
        for prompt_index, metadata in enumerate(rows):
            prompt = str(metadata["prompt"]).strip()
            for sample_index in range(args.samples_per_prompt):
                flat_index = len(entries)
                prompt_handle.write(prompt + "\n")
                entries.append(
                    {
                        "flat_index": flat_index,
                        "prompt_index": prompt_index,
                        "sample_index": sample_index,
                        "prompt": prompt,
                        "metadata": metadata,
                    }
                )
                tag = sanitize_metric_tag(metadata.get("tag", "unknown"))
                align_rows.append(
                    {
                        "index": flat_index,
                        "prompt": prompt,
                        "style": tag,
                        "category": tag,
                        "metric": "hps",
                    }
                )

    map_data = {
        "metadata_jsonl": str(Path(args.metadata_jsonl).resolve()),
        "samples_per_prompt": args.samples_per_prompt,
        "num_prompts": len(rows),
        "num_images": len(entries),
        "entries": entries,
    }
    with output_map.open("w", encoding="utf-8") as map_handle:
        json.dump(map_data, map_handle, indent=2)

    if args.output_align_metadata:
        output_align_metadata = Path(args.output_align_metadata)
        output_align_metadata.parent.mkdir(parents=True, exist_ok=True)
        with output_align_metadata.open("w", encoding="utf-8") as align_handle:
            json.dump(align_rows, align_handle, indent=2)

    print(
        "GENEVAL_PREPARED "
        f"prompts={len(rows)} images={len(entries)} "
        f"prompt_file={output_prompts} map={output_map}",
        flush=True,
    )


def link_or_copy(src, dst, mode):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"unknown copy mode: {mode}")


def format_images(args):
    data = load_map(args.map)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    written_metadata = set()
    for entry in data["entries"]:
        flat_index = int(entry["flat_index"])
        prompt_index = int(entry["prompt_index"])
        sample_index = int(entry["sample_index"])
        src = image_path_for_index(args.img_dir, flat_index)
        prompt_dir = output_dir / f"{prompt_index:05d}"
        samples_dir = prompt_dir / "samples"
        dst = samples_dir / f"{sample_index:04d}.png"
        link_or_copy(src, dst, args.copy_mode)
        if prompt_index not in written_metadata:
            prompt_dir.mkdir(parents=True, exist_ok=True)
            with (prompt_dir / "metadata.jsonl").open("w", encoding="utf-8") as handle:
                json.dump(entry["metadata"], handle)
                handle.write("\n")
            written_metadata.add(prompt_index)
        count += 1

    print(
        "GENEVAL_FORMATTED "
        f"prompts={len(written_metadata)} images={count} output_dir={output_dir}",
        flush=True,
    )


def count_images(args):
    data = load_map(args.map)
    print(int(data.get("num_images", len(data["entries"]))))


def main():
    parser = argparse.ArgumentParser(description="Prepare and format images for official GenEval evaluation.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-prompts")
    prepare.add_argument("--metadata-jsonl", required=True)
    prepare.add_argument("--output-prompts", required=True)
    prepare.add_argument("--output-map", required=True)
    prepare.add_argument("--output-align-metadata", default="")
    prepare.add_argument("--samples-per-prompt", type=int, default=4)
    prepare.add_argument("--limit-prompts", type=int, default=0)
    prepare.set_defaults(func=prepare_prompts)

    formatter = subparsers.add_parser("format-images")
    formatter.add_argument("--img-dir", required=True)
    formatter.add_argument("--map", required=True)
    formatter.add_argument("--output-dir", required=True)
    formatter.add_argument("--copy-mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    formatter.set_defaults(func=format_images)

    counter = subparsers.add_parser("count")
    counter.add_argument("--map", required=True)
    counter.set_defaults(func=count_images)

    args = parser.parse_args()
    if getattr(args, "samples_per_prompt", 1) < 1:
        raise ValueError("--samples-per-prompt must be >= 1")
    args.func(args)


if __name__ == "__main__":
    main()
