"""Paired held-out pilot: learned state policy versus synthetic camera policy."""
import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

import dataset
import expert
from interactive import run_vision
import model as m
from navigation import load_policy, rollout_policy


def compact(result):
    return {key: result[key] for key in ("status","distance_cm","duration_s")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("dataset"))
    parser.add_argument("--policy",type=Path,default=Path("navigation-results/navigation_policy.json.gz"))
    parser.add_argument("--vision",type=Path,default=Path("vision-results/random_100.pt"))
    parser.add_argument("--out",type=Path,default=Path("integration-results.json"))
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--seed",type=int,default=8271)
    parser.add_argument("--count",type=int,default=10)
    parser.add_argument("--segmentation", choices=("unet","color"), default="unet")
    args=parser.parse_args()
    policy=load_policy(str(args.policy),device="cpu")
    vision=None
    if args.segmentation == "unet":
        import torch
        from vision_ml import load_vision
        torch.set_num_threads(2)
        vision=load_vision(str(args.vision),device=args.device)
    rng=np.random.default_rng(args.seed)
    report={"selection_seed":args.seed,"requested_count_per_split":args.count,
            "policy":args.policy.name,"vision":args.vision.name if vision is not None else None,
            "segmentation":args.segmentation,
            "policy_sha256":sha256(args.policy.read_bytes()).hexdigest(),
            "vision_sha256":sha256(args.vision.read_bytes()).hexdigest() if vision is not None else None,
            "dataset_manifest":json.loads((args.data/"manifest.json").read_text()),
            "notes":["Same sampled layouts and checkpoints in both modes; no tuning on these held-out layouts.",
                     "Camera mode uses known fixed calibration, predicted segmentation and brightness-based front-marker disambiguation.",
                     "Camera mode stops using estimated geometry or policy stop; privileged mode uses actual geometry to terminate at parking. Both measure real simulator outcome.",
                     "Per trial camera seed held fixed across all frames; OOD uses shifted rendering. Pilot sample is small and not indicative of real-world generalization."],
            "splits":{}}
    for split in ("test","ood"):
        episodes=list(dataset.episodes(args.data/f"ParkPilot-{split}.zip"))
        selected=rng.choice(len(episodes),size=min(args.count,len(episodes)),replace=False)
        rows=[]
        for idx in selected:
            e=episodes[int(idx)]
            l=expert.Layout(m.Pose(*e["start"]),m.Pose(*e["target"]),e["obstacles_xyxy_cm"])
            camera_seed=int(rng.integers(0,2**32,dtype=np.uint64))
            privileged=rollout_policy(l,policy)
            camera_result=run_vision(l,policy,vision,seed=camera_seed,
                                    shifted=split=="ood",include_preview=False,segmentation=args.segmentation)
            row={"layout_id":e["layout_id"],"camera_seed":camera_seed,
                 "expert_status":e["planner_status"],"privileged":compact(privileged),
                 "camera":compact(camera_result),
                 "camera_detail":camera_result["detail"],
                 "camera_compute_s":camera_result["computation_s"]}
            rows.append(row)
            print(split,row["layout_id"],row["privileged"]["status"],row["camera"]["status"],flush=True)
        report["splits"][split]={"trials":len(rows),
                                 "privileged":dict(Counter(r["privileged"]["status"] for r in rows)),
                                 "camera":dict(Counter(r["camera"]["status"] for r in rows)),
                                 "rows":rows}
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2,allow_nan=False)+"\n")
    print(json.dumps({s:{k:v for k,v in x.items() if k!="rows"} for s,x in report["splits"].items()},indent=2))


if __name__=="__main__":
    main()
