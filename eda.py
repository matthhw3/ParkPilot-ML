"""Reproducible exploratory summary of the immutable ParkPilot data archives.

Checks grouped split integrity, hashes and manifest counts, then measures class
imbalance, scene complexity, expert outcomes and command distributions. This is
not a full annotation/physics audit; run validate.py for that separately.
"""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import hypot
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(z, name):
    with z.open(name) as f:
        return [json.loads(line) for line in f]


def file_hash(path):
    digest = sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def describe(values):
    """Small, JSON-serializable numerical summary; null for empty samples."""
    if not values:
        return None
    return {
        "min": round(float(np.min(values)), 5),
        "mean": round(float(np.mean(values)), 5),
        "median": round(float(np.median(values)), 5),
        "p90": round(float(np.quantile(values, 0.9)), 5),
        "max": round(float(np.max(values)), 5),
    }


def classify_action(left, right):
    # The current generator only uses forward, pivot and stop primitives.
    # Unexpected future actions are counted explicitly instead of misclassified.
    if abs(left) < 1e-9 and abs(right) < 1e-9:
        return "stop"
    if abs(left - right) < 1e-9:
        return "forward" if left > 0 else "reverse"
    if abs(left + right) < 1e-9:
        return "pivot_left" if right > 0 else "pivot_right"
    return "arc"


def unique_insert(seen, value, message):
    require(value not in seen, message)
    seen.add(value)


def explore(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    classes = manifest["classes"]
    require(list(map(int, classes)) == list(range(len(classes))),
            "This EDA expects contiguous semantic class IDs in order")
    seen_layouts, seen_geometries, seen_samples, seen_rgb = set(), set(), set(), set()
    report = {
        "dataset_version": manifest["version"],
        "seed": manifest["seed"],
        "manifest_sha256": file_hash(root / "manifest.json"),
        "frames_per_layout": manifest["frames_per_layout"],
        "splits": {},
    }

    for split, expected in manifest["splits"].items():
        path = root / expected["archive"]
        require(file_hash(path) == expected["sha256"], f"{split}: archive checksum mismatch")
        layout_groups = Counter()
        status = Counter()
        actions = Counter()
        action_seconds = Counter()
        distances, obstacles, occupancies = [], [], []
        route_lengths, duration, transition_lengths, step_dt = [], [], [], []
        total_pixels = np.zeros(len(classes), dtype=np.int64)
        per_image_pixels = [[] for _ in classes]
        yaw, tilt = [], []
        with ZipFile(path) as z:
            episodes = {}
            for ep in rows(z, "episodes.jsonl"):
                lid = ep["layout_id"]
                require(ep["split"] == split, f"{lid}: wrong episode split")
                unique_insert(seen_layouts, lid, f"Repeated layout ID: {lid}")
                rects = ep["obstacles_xyxy_cm"]
                geom = sha256(json.dumps([ep["target"], sorted(rects)], separators=(",", ":")).encode()).hexdigest()
                require(geom == ep["geometry_fingerprint"], f"{lid}: geometry fingerprint mismatch")
                unique_insert(seen_geometries, geom, f"Repeated scene geometry: {lid}")
                episodes[lid] = ep
                status[ep["planner_status"]] += 1
                obstacles.append(len(rects))
                occupancies.append(sum((r[2] - r[0]) * (r[3] - r[1]) for r in rects)
                                   / (manifest["world"]["width_cm"] * manifest["world"]["height_cm"]))
                distances.append(hypot(ep["start"][0] - ep["target"][0],
                                       ep["start"][1] - ep["target"][1]))
                steps = ep["transitions"]
                require(bool(steps) == (ep["planner_status"] == "success"),
                        f"{lid}: expert status inconsistent with transitions")
                if steps:
                    transition_lengths.append(len(steps))
                    route_lengths.append(ep["path_length_cm"])
                    duration.append(sum(row[5] for row in steps))
                    for row in steps:
                        action = classify_action(row[3], row[4])
                        actions[action] += 1
                        action_seconds[action] += row[5]
                        step_dt.append(row[5])
            images = rows(z, "samples.jsonl")
            for sample in images:
                sid, lid = sample["sample_id"], sample["layout_id"]
                require(sample["split"] == split and lid in episodes,
                        f"{sid}: sample belongs to a different/missing layout")
                unique_insert(seen_samples, sid, f"Repeated sample ID: {sid}")
                layout_groups[lid] += 1
                digest = sha256(z.read(sample["rgb"])).hexdigest()
                require(digest == sample["rgb_sha256"], f"{sid}: RGB hash mismatch")
                unique_insert(seen_rgb, digest, f"Duplicate RGB bytes: {sid}")
                with Image.open(BytesIO(z.read(sample["semantic_mask"]))) as mask:
                    arr = np.array(mask)
                require(arr.shape == (sample["height"], sample["width"]),
                        f"{sid}: invalid mask dimensions")
                require(np.issubdtype(arr.dtype, np.integer)
                        and arr.min() >= 0 and arr.max() < len(classes),
                        f"{sid}: unexpected mask label")
                counts = np.bincount(arr.ravel(), minlength=len(classes))
                total_pixels += counts
                for c, value in enumerate(counts):
                    per_image_pixels[c].append(float(value / arr.size))
                yaw.append(abs(sample["camera_yaw_deg"]))
                tilt.append(abs(sample["camera_tilt"]))
        require(status == Counter(expected["planner_status"]), f"{split}: status counts disagree with manifest")
        require(len(episodes) == expected["layouts"] and len(images) == expected["images"],
                f"{split}: layout/image counts disagree with manifest")
        require(sum(actions.values()) == expected["transitions"], f"{split}: transition counts disagree with manifest")
        require(layout_groups == Counter({lid: manifest["frames_per_layout"] for lid in episodes}),
                f"{split}: incorrect number of images for at least one layout")
        total = int(total_pixels.sum())
        report["splits"][split] = {
            "layouts": len(episodes),
            "images": len(images),
            "images_per_layout": manifest["frames_per_layout"],
            "class_pixels": {
                name: {
                    "pixels": int(total_pixels[int(idx)]),
                    "pixel_fraction": round(float(total_pixels[int(idx)] / total), 8),
                    "per_image_fraction": describe(per_image_pixels[int(idx)]),
                }
                for idx, name in classes.items()
            },
            "obstacles_per_layout": describe(obstacles),
            "obstacle_world_area_fraction": describe(occupancies),
            "start_to_goal_distance_cm": describe(distances),
            "absolute_camera_yaw_degrees": describe(yaw),
            "absolute_camera_tilt": describe(tilt),
            "expert": {
                "status": dict(status),
                "success_rate": round(status["success"] / len(episodes), 6),
                "transitions": sum(actions.values()),
                "transitions_per_success": describe(transition_lengths),
                "path_length_cm_per_success": describe(route_lengths),
                "duration_seconds_per_success": describe(duration),
                "transition_dt_seconds": describe(step_dt),
                "action_counts": dict(sorted(actions.items())),
                "action_seconds": {k: round(v, 5) for k, v in sorted(action_seconds.items())},
            }
        }
    report["integrity"] = {
        "layout_ids_unique": len(seen_layouts),
        "geometry_fingerprints_unique": len(seen_geometries),
        "sample_ids_unique": len(seen_samples),
        "rgb_hashes_unique": len(seen_rgb),
        "all_archive_checksums_match": True,
        "all_groups_match_manifest": True,
        "cross_split_exact_geometry_overlap": 0,
        "cross_split_exact_rgb_overlap": 0,
    }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path, help="directory containing manifest and ZIPs")
    p.add_argument("--out", type=Path, help="write JSON report (also printed if omitted)")
    args = p.parse_args()
    data = explore(args.dataset)
    output = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf8")
        print(f"Wrote {args.out}")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
