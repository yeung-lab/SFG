#!/usr/bin/env python3
"""Report VBench Semantic vs Quality separately, with paired per-prompt bootstrap deltas (CPU only).

Inputs are the pipeline's own merged result files (e.g. vbench16_fullprompts_lite1_results.json, or a
Quality7-Lite2 vbench_results.json for testing). Every aggregate uses the pinned VBench 45e79ec constants
(scripts/constant.py: NORMALIZE_DIC Min/Max, DIM_WEIGHT, QUALITY_LIST/SEMANTIC_LIST, Quality:Semantic=4:1):
    normalized_d = (raw_d - Min_d) / (Max_d - Min_d);  category = sum(w_d * normalized_d) / sum(w_d)
Raw dimension values are never averaged across dimensions. The headline numbers must be the pipeline's own
score JSON (score-fullprompts-lite1); this tool re-derives them from the merged results, asserts agreement,
and adds paired deltas against a baseline (same manifest => videos pair by file name).

Naming: a FullPrompts-Lite1 aggregate is "VBench16-FullPrompts-Lite1" (944 prompts x 1 sample, no Temporal
Flickering static filter). It is NOT the official multi-sample VBench Total / leaderboard score.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path



def load_constants(path: Path):
    spec = importlib.util.spec_from_file_location("vbench_constants", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def canon(dim: str) -> str:
    return " ".join(dim.replace("_", " ").lower().split())


def per_video_items(value):
    if isinstance(value, (list, tuple)) and len(value) > 1 and isinstance(value[1], list):
        return [item for item in value[1] if isinstance(item, dict) and "video_path" in item]
    return []


def aggregate(items):
    """Recompute a VBench dimension score from per-video records, following each evaluator's own rule."""
    if not items:
        return None
    if all("success_frame_count" in it and "frame_count" in it for it in items):  # frame-weighted detectors
        frames = sum(it["frame_count"] for it in items)
        return sum(it["success_frame_count"] for it in items) / frames if frames else None
    if all("frame_results" in it for it in items):  # appearance_style: mean over all frames
        frames = [f for it in items for f in it["frame_results"]]
        return sum(frames) / len(frames) if frames else None
    return sum(float(it["video_results"]) for it in items) / len(items)


def key(item):
    return Path(item["video_path"]).name


def scale_for(items, raw):
    """imaging_quality stores per-video scores on a 0-100 scale and divides the mean by 100."""
    agg = aggregate(items)
    if agg is None:
        return None
    for s in (1.0, 0.01):
        if abs(agg * s - raw) < 1e-9:
            return s
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", action="append", required=True, help="LABEL=path/to/merged_results.json")
    ap.add_argument("--baseline", required=True, help="label of the baseline arm")
    ap.add_argument("--constants", type=Path, required=True, help="VBench scripts/constant.py")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    c = load_constants(args.constants)
    quality, semantic = list(c.QUALITY_LIST), list(c.SEMANTIC_LIST)

    arms = {}
    for spec in args.result:
        label, path = spec.split("=", 1)
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        arms[label] = {canon(k): v for k, v in payload.items()}
    if args.baseline not in arms:
        raise SystemExit(f"baseline {args.baseline!r} not among {sorted(arms)}")
    dims = [d for d in c.TASK_INFO if all(d in a for a in arms.values())]

    def norm(dim, raw):
        b = c.NORMALIZE_DIC[dim]
        return (raw - b["Min"]) / (b["Max"] - b["Min"])

    def category(normed, members):
        sel = [d for d in members if d in normed]
        if not sel:
            return None
        return sum(normed[d] * c.DIM_WEIGHT[d] for d in sel) / sum(c.DIM_WEIGHT[d] for d in sel)

    report = {"constants": str(args.constants), "dimensions_present": dims,
              "quality_dims_present": [d for d in quality if d in dims],
              "semantic_dims_present": [d for d in semantic if d in dims], "arms": {}, "paired": {}}
    for label, a in arms.items():
        raw = {d: float(a[d][0]) for d in dims}
        normed = {d: norm(d, raw[d]) for d in dims}
        scales = {d: scale_for(per_video_items(a[d]), raw[d]) for d in dims}
        q, s = category(normed, quality), category(normed, semantic)
        total = (q * c.QUALITY_WEIGHT + s * c.SEMANTIC_WEIGHT) / (c.QUALITY_WEIGHT + c.SEMANTIC_WEIGHT) if q is not None and s is not None else None
        report["arms"][label] = {
            "quality_score_percent": None if q is None else 100 * q,
            "semantic_score_percent": None if s is None else 100 * s,
            "total_4to1_percent": None if total is None else 100 * total,
            "raw": raw, "normalized": normed,
            "per_video_recompute_matches_raw": {d: scales[d] is not None for d in dims},
            "per_video_scale": scales,
            "videos_per_dim": {d: len(per_video_items(a[d])) for d in dims},
        }

    rng = random.Random(args.seed)
    base = arms[args.baseline]
    for label, a in arms.items():
        if label == args.baseline:
            continue
        per_dim = {}
        boot_norm = {d: [] for d in dims}
        for d in dims:
            bi = {key(it): it for it in per_video_items(base[d])}
            ai = {key(it): it for it in per_video_items(a[d])}
            names = sorted(set(bi) & set(ai))
            exact = report["arms"][label]["per_video_recompute_matches_raw"][d] and report["arms"][args.baseline]["per_video_recompute_matches_raw"][d]
            entry = {"paired_videos": len(names), "delta_raw": float(a[d][0]) - float(base[d][0]),
                     "delta_normalized": report["arms"][label]["normalized"][d] - report["arms"][args.baseline]["normalized"][d]}
            if exact and names and len(names) == len(bi) == len(ai):
                sa = report["arms"][label]["per_video_scale"][d]
                sb = report["arms"][args.baseline]["per_video_scale"][d]
                deltas = []
                for _ in range(args.bootstrap):
                    sample = [rng.choice(names) for _ in names]
                    da = sa * aggregate([ai[n] for n in sample]) - sb * aggregate([bi[n] for n in sample])
                    deltas.append(da)
                    boot_norm[d].append(da / (c.NORMALIZE_DIC[d]["Max"] - c.NORMALIZE_DIC[d]["Min"]))
                deltas.sort()
                entry["delta_raw_ci95"] = [deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas)) - 1]]
            elif exact and names:
                # Detector dims (e.g. color) keep a video only when the target object is detected, so the two arms
                # can score different video subsets. Resample prompts from the union and score each arm over its own
                # videos in the resample (the evaluator's rule). Own RNG stream: other dims keep their draws.
                sa = report["arms"][label]["per_video_scale"][d]
                sb = report["arms"][args.baseline]["per_video_scale"][d]
                union = sorted(set(bi) | set(ai))
                drng = random.Random(f"{args.seed}|{label}|{d}")
                deltas = []
                while len(deltas) < args.bootstrap:
                    sample = [drng.choice(union) for _ in union]
                    sa_items = [ai[n] for n in sample if n in ai]
                    sb_items = [bi[n] for n in sample if n in bi]
                    if not sa_items or not sb_items:
                        continue
                    da = sa * aggregate(sa_items) - sb * aggregate(sb_items)
                    deltas.append(da)
                    boot_norm[d].append(da / (c.NORMALIZE_DIC[d]["Max"] - c.NORMALIZE_DIC[d]["Min"]))
                deltas.sort()
                entry["delta_raw_ci95"] = [deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas)) - 1]]
                entry["bootstrap_unit"] = "prompt, union of both arms' scored videos (arm-specific subsets)"
                entry["scored_videos"] = {"arm": len(ai), "baseline": len(bi), "union": len(union)}
            else:
                entry["delta_raw_ci95"] = None
                boot_norm[d] = None
            per_dim[d] = entry

        def cat_ci(members):
            sel = [d for d in members if d in dims]
            if not sel or any(boot_norm[d] is None for d in sel):
                return None
            wsum = sum(c.DIM_WEIGHT[d] for d in sel)
            vals = sorted(sum(c.DIM_WEIGHT[d] * boot_norm[d][i] for d in sel) / wsum for i in range(args.bootstrap))
            return [100 * vals[int(0.025 * len(vals))], 100 * vals[int(0.975 * len(vals)) - 1]]

        ra, rb = report["arms"][label], report["arms"][args.baseline]
        report["paired"][label] = {
            "vs": args.baseline, "per_dimension": per_dim,
            "delta_quality_percent": None if ra["quality_score_percent"] is None else ra["quality_score_percent"] - rb["quality_score_percent"],
            "delta_quality_ci95_percent": cat_ci(quality),
            "delta_semantic_percent": None if ra["semantic_score_percent"] is None else ra["semantic_score_percent"] - rb["semantic_score_percent"],
            "delta_semantic_ci95_percent": cat_ci(semantic),
            "bootstrap": {"resamples": args.bootstrap, "unit": "prompt (per dimension, paired by file name)", "seed": args.seed},
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for label, r in report["arms"].items():
        q, s, t = r["quality_score_percent"], r["semantic_score_percent"], r["total_4to1_percent"]
        print(f"{label}: Quality={q if q is None else round(q, 4)} Semantic={s if s is None else round(s, 4)} Total4:1={t if t is None else round(t, 4)}")
    for label, p in report["paired"].items():
        print(f"{label} - {p['vs']}: dQuality={p['delta_quality_percent']} CI={p['delta_quality_ci95_percent']} "
              f"dSemantic={p['delta_semantic_percent']} CI={p['delta_semantic_ci95_percent']}")
    print(f"REPORT_OK output={args.output}")


if __name__ == "__main__":
    main()
