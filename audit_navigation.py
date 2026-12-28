"""Correct inference normalization using only training feature variance.

The first behavior cloning run standardized constant training dimensions with a
small denominator. Extra OOD obstacle slots then produced huge activations of
untrained input weights. Masking never-varying dimensions is the correction;
weights are unchanged. Fresh held-out layouts are needed for comparison.
"""
from pathlib import Path
import argparse,json
import numpy as np
from train_navigation import data
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("pilot_dir",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    X,_,_=data(a.dataset/"ParkPilot-train.zip")
    j=json.loads((a.pilot_dir/"navigation_policy.json").read_text())
    active=X.std(axis=0)>1e-6
    j["active"]=active.tolist()
    (a.out/"navigation_policy.json").write_text(json.dumps(j,separators=(',',':'))+'\n')
    ck=torch.load(a.pilot_dir/"navigation_policy.pt",map_location="cpu",weights_only=True)
    ck["active"]=torch.from_numpy(active)
    torch.save(ck,a.out/"navigation_policy.pt")
    (a.out/"navigation_preprocess_audit.json").write_text(json.dumps({"active_features":int(active.sum()),"total_features":len(active),
        "masked_feature_indices":np.where(~active)[0].tolist(),"method":"mask dimensions constant across training transitions; retain original learned weights; no held-out data used"},indent=2)+'\n')
if __name__=="__main__":
    main()
