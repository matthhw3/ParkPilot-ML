"""Evaluate learned closed-loop navigation and stored A* on identical held-out layouts."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import argparse
import json
import statistics
from zipfile import ZipFile
from dataset import episodes
import expert, model as m
from navigation import load_policy,rollout_policy

_POLICY=None
def setup(policy):
    global _POLICY
    _POLICY=load_policy(policy)

def run(e):
    layout=expert.Layout(m.Pose(*e["start"]),m.Pose(*e["target"]),e["obstacles_xyxy_cm"])
    out=rollout_policy(layout,_POLICY)
    base_status=e["planner_status"]
    both=out["status"]=="success" and base_status=="success"
    efficiency=(e["path_length_cm"]/out["distance_cm"] if out["distance_cm"]>0 else None) if both else None
    return dict(layout_id=e["layout_id"],split=e["split"],status=out["status"],distance_cm=out["distance_cm"],
        duration_s=out["duration_s"],steps=len(out["transitions"]),expert_status=base_status,
        expert_distance_cm=e["path_length_cm"],expert_duration_s=sum(r[5] for r in e["transitions"]),
        expert_over_learned_path_ratio=efficiency)

def evaluate(results):
    n=len(results)
    prop=lambda key: {k:v/n for k,v in sorted(Counter(r[key] for r in results).items())}
    avg=lambda v: statistics.mean(v) if v else None
    rates=prop("status")
    expert_rates=prop("expert_status")
    both=[r for r in results if r["expert_over_learned_path_ratio"] is not None]
    return {"episodes":n,"learned_counts":dict(Counter(r["status"] for r in results)),
        "learned_rates":rates,"expert_counts":dict(Counter(r["expert_status"] for r in results)),
        "expert_rates":expert_rates,"learned_success_given_expert_success":sum(r["status"]=="success" for r in results if r["expert_status"]=="success")/max(1,sum(r["expert_status"]=="success" for r in results)),
        "both_success_count":len(both),"mean_expert_over_learned_path_ratio_both_success":avg([r["expert_over_learned_path_ratio"] for r in both]),
        "mean_learned_distance_cm_both_success":avg([r["distance_cm"] for r in both]),
        "mean_expert_distance_cm_both_success":avg([r["expert_distance_cm"] for r in both]),
        "mean_learned_duration_s_both_success":avg([r["duration_s"] for r in both]),
        "mean_expert_duration_s_both_success":avg([r["expert_duration_s"] for r in both])}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("policy",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--splits",nargs="+",default=["test","ood"])
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    report={}
    if args.workers==1:
        setup(args.policy)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup,initargs=(args.policy,)) as pool:
        for split in args.splits:
            e=list(episodes(args.dataset/f"ParkPilot-{split}.zip"))
            results=list(map(run,e) if args.workers==1 else pool.map(run,e,chunksize=3))
            report[split]=evaluate(results)
            (args.out/f"{split}_episodes.jsonl").write_text(''.join(json.dumps(r)+'\n' for r in results))
            print(split,json.dumps(report[split]),flush=True)
    (args.out/"navigation_evaluation.json").write_text(json.dumps(report,indent=2)+'\n')
if __name__=="__main__":
    main()
