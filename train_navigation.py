"""Train a compact imitation-learning MLP and export portable inference JSON."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import model as m
import expert
from dataset import episodes
from navigation import (FEATURE_VERSION, ACTION_NAMES, FEATURES, DT_MIN, DT_MAX, prepare, observation, action_class)

def data(archive):
    x,y,t=[],[],[]
    for e in episodes(archive,successful_only=True):
        layout=expert.Layout(m.Pose(*e["start"]),m.Pose(*e["target"]),e["obstacles_xyxy_cm"])
        geo=prepare(layout)
        for row in e["transitions"]:
            x.append(observation(geo,m.Pose(*row[:3])))
            y.append(action_class(row))
            t.append(np.clip((row[5]-DT_MIN)/(DT_MAX-DT_MIN),0,1))
    return np.asarray(x,np.float32),np.asarray(y,np.int64),np.asarray(t,np.float32)

class Navigator(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(FEATURES,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU())
        self.logits=nn.Linear(64,4)
        self.duration=nn.Linear(64,4)
    def forward(self,x):
        h=self.hidden(x)
        return self.logits(h),self.duration(h)

def metrics(net,x,y,t):
    with torch.no_grad():
        l,ds=net(x)
        actions=l.argmax(1)
        duration=torch.sigmoid(ds.gather(1,y[:,None])[:,0])
        recall=[float((actions[y==c]==c).float().mean()) for c in range(4)]
        return {"accuracy":float((actions==y).float().mean()),"macro_recall":sum(recall)/len(recall),
            "recall":dict(zip(ACTION_NAMES,recall)),"teacher_duration_mae_s":float((duration-t).abs().mean())*(DT_MAX-DT_MIN)}

def export(net,mean,scale,active):
    def layer(m):
        return {"weight":m.weight.detach().cpu().tolist(),"bias":m.bias.detach().cpu().tolist()}
    return {"feature_version":FEATURE_VERSION,"actions":ACTION_NAMES,"mean":mean.tolist(),"scale":scale.tolist(),"active":active.tolist(),
        "hidden":[layer(m) for m in net.hidden if isinstance(m,nn.Linear)],
        "logits":layer(net.logits),"duration":layer(net.duration),"dt_min_s":DT_MIN,"dt_max_s":DT_MAX}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=36)
    p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--seed",type=int,default=78103)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",default="auto")
    args=p.parse_args()
    if min(args.epochs,args.batch_size,args.threads)<=0:
        p.error("Positive arguments required")
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    X,Y,T=data(args.dataset/"ParkPilot-train.zip")
    V,L,U=data(args.dataset/"ParkPilot-val.zip")
    mean=X.mean(axis=0); std=X.std(axis=0); active=std>1e-6; scale=np.maximum(std,.02)
    tt=lambda z: torch.from_numpy(z).to(device)
    x,y,t=tt(((X-mean)/scale)*active),tt(Y),tt(T)
    vx,vy,vt=tt(((V-mean)/scale)*active),tt(L),tt(U)
    counts=np.bincount(Y,minlength=4)
    w=np.sqrt(counts.max()/np.maximum(counts,1)).astype(np.float32)
    w=np.minimum(w,3.5)
    weight=tt(w)
    net=Navigator().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00015)
    best=-1.
    best_state=None
    history=[]
    print(f"Train {len(Y)} transitions; val {len(L)}; device={device}; counts={counts.tolist()}",flush=True)
    for epoch in range(args.epochs):
        net.train()
        order=torch.randperm(len(y),device=device)
        loss_total=0.
        for b in order.split(args.batch_size):
            opt.zero_grad()
            logits,ds=net(x[b])
            dur=torch.sigmoid(ds.gather(1,y[b,None])[:,0])
            loss=F.cross_entropy(logits,y[b],weight=weight)+.6*F.smooth_l1_loss(dur,t[b],beta=.1)
            loss.backward()
            opt.step()
            loss_total+=float(loss.detach())*len(b)
        sched.step()
        net.eval()
        v=metrics(net,vx,vy,vt)
        summary={"epoch":epoch+1,"train_loss":loss_total/len(y),**v}
        history.append(summary)
        # Validation action accuracy plus macro recall; test/OOD are not used for selection.
        score=.7*v["accuracy"]+.3*v["macro_recall"]-.2*v["teacher_duration_mae_s"]
        if score>best:
            best=score
            best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            best_epoch=epoch+1
        if epoch==0 or (epoch+1)%5==0:
            print(summary,flush=True)
    net.load_state_dict(best_state)
    final=metrics(net,vx,vy,vt)
    torch.save({"model":best_state,"mean":torch.from_numpy(mean),"scale":torch.from_numpy(scale),"active":torch.from_numpy(active),
          "feature_version":FEATURE_VERSION,"best_epoch":best_epoch,"seed":args.seed},args.out/"navigation_policy.pt")
    (args.out/"navigation_policy.json").write_text(json.dumps(export(net,mean,scale,active),separators=(',',':'))+'\n')
    (args.out/"navigation_training.json").write_text(json.dumps({"seed":args.seed,"device":str(device),
        "train_transitions":len(Y),"val_transitions":len(L),"class_counts":dict(zip(ACTION_NAMES,counts.tolist())),
        "epochs":args.epochs,"best_epoch":best_epoch,"selection":"0.7 accuracy + 0.3 macro recall - 0.2 duration MAE (validation)",
        "val_metrics":final,"history":history},indent=2)+'\n')
    print(f"Best epoch {best_epoch}: {final}",flush=True)
if __name__=="__main__":
    main()
