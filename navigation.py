"""Behavior-cloning policy inference and closed-loop simulated evaluation.

Inputs are privileged simulator geometry and current pose only (not pixels).
No future expert action, route, or previous pilot trajectory is used in inference.
"""
from dataclasses import dataclass
from math import cos, sin, pi, hypot, radians
from pathlib import Path
import json
import gzip
import numpy as np
import model as m
import expert

FEATURE_VERSION="ego-rays-v1"
ACTION_NAMES=("forward","left","right","stop")
RAY_COUNT=24
MAX_RECTS=12
DT_MAX=expert.DT
DT_MIN=.025

@dataclass
class Geometry:
    layout: expert.Layout
    clearance: expert.Clearance
    original: list
    expanded: np.ndarray
    rects: np.ndarray

def prepare(layout):
    c=expert.Clearance(layout.rects)
    return Geometry(layout,c,layout.obstacles(),np.asarray(c.rects,dtype=np.float32).reshape(-1,4),
                    np.asarray(layout.rects,dtype=np.float32).reshape(-1,4))

RAY_ANGLES=np.arange(RAY_COUNT,dtype=np.float32)*2*pi/RAY_COUNT
RAY_COS=np.cos(RAY_ANGLES)
RAY_SIN=np.sin(RAY_ANGLES)
FEATURES=18+RAY_COUNT+MAX_RECTS*5

def observation(geometry,pose):
    """Ego-centric goal coordinates, relative orientation, ray clearance and rectangles."""
    g=geometry.layout.target
    t=radians(pose.angle)
    c,s=cos(t),sin(t)
    dx,dy=g.x-pose.x,g.y-pose.y
    f,l=c*dx+s*dy,-s*dx+c*dy
    d=hypot(dx,dy)
    a=radians(g.angle-pose.angle)
    x=np.array([f/360,l/360,d/360,f/max(d,1e-6),l/max(d,1e-6),
        cos(2*a),sin(2*a),c,s,
        pose.x/m.ROOM_W,pose.y/m.ROOM_H,
        (m.ROOM_W-pose.x)/m.ROOM_W,(m.ROOM_H-pose.y)/m.ROOM_H,
        abs(f)/m.ZONE_LENGTH,abs(l)/m.ZONE_LENGTH,
        float(geometry.clearance.line((pose.x,pose.y),(g.x,g.y))),
        cos(a),sin(a)],dtype=np.float32)
    # AABB expanded by an enclosing vehicle disk: clearance rays, not oracle routes.
    vx=c*RAY_COS-s*RAY_SIN
    vy=s*RAY_COS+c*RAY_SIN
    with np.errstate(divide='ignore',invalid='ignore'):
        bx=np.where(vx>0,(m.ROOM_W-expert.MARGIN-pose.x)/vx,(expert.MARGIN-pose.x)/vx)
        by=np.where(vy>0,(m.ROOM_H-expert.MARGIN-pose.y)/vy,(expert.MARGIN-pose.y)/vy)
    ray=np.maximum(0,np.minimum(bx,by))
    if len(geometry.expanded):
        q=geometry.expanded
        # Small epsilon avoids division-by-zero at horizontal/vertical headings.
        xv=np.where(abs(vx)<1e-7,np.where(vx<0,-1e-7,1e-7),vx)[:,None]
        yv=np.where(abs(vy)<1e-7,np.where(vy<0,-1e-7,1e-7),vy)[:,None]
        x1=(q[:,0]-pose.x)/xv;x2=(q[:,2]-pose.x)/xv
        y1=(q[:,1]-pose.y)/yv;y2=(q[:,3]-pose.y)/yv
        near=np.maximum(np.minimum(x1,x2),np.minimum(y1,y2))
        far=np.minimum(np.maximum(x1,x2),np.maximum(y1,y2))
        hit=far>=np.maximum(near,0)
        ray=np.minimum(ray,np.where(hit,np.maximum(near,0),np.inf).min(axis=1))
    ray=np.minimum(ray,100)/100
    blocks=np.zeros((MAX_RECTS,5),dtype=np.float32)
    if len(geometry.rects):
        b=geometry.rects
        ux=(b[:,0]+b[:,2])/2-pose.x
        uy=(b[:,1]+b[:,3])/2-pose.y
        order=np.argsort(ux*ux+uy*uy,kind="stable")[:MAX_RECTS]
        blocks[:len(order)]=np.column_stack(((ux*c+uy*s)[order]/360,(-ux*s+uy*c)[order]/360,
            (b[:,2]-b[:,0])[order]/70,(b[:,3]-b[:,1])[order]/70,np.ones(len(order))))
    return np.concatenate((x,ray.astype(np.float32),blocks.ravel()))

def action_class(row):
    l,r=row[3:5]
    if abs(l)+abs(r)<1e-6: return 3
    if abs(l-r)<1e-6: return 0
    return 1 if r>l else 2

@dataclass
class Policy:
    mean: np.ndarray
    scale: np.ndarray
    layers: list
    logit: tuple
    duration: tuple
    active: np.ndarray | None = None

def load_policy(path,device="cpu"):
    """Portable NumPy inference; training may use CUDA, deployment is CPU."""
    if device!="cpu":
        raise ValueError("Portable JSON inference uses CPU; CUDA is available for training.")
    path=Path(path)
    j=json.loads(gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_text())
    if j["feature_version"]!=FEATURE_VERSION:
        raise ValueError("Model and observation version differ.")
    tensor=lambda x: np.asarray(x,dtype=np.float32)
    pair=lambda x:(tensor(x["weight"]),tensor(x["bias"]))
    return Policy(tensor(j["mean"]),tensor(j["scale"]),[pair(x) for x in j["hidden"]],pair(j["logits"]),pair(j["duration"]),tensor(j["active"]) if "active" in j else None)

def predict(features, policy):
    v=(features-policy.mean)/policy.scale
    if policy.active is not None:
        v*=policy.active
    for w,b in policy.layers:
        v=np.maximum(w@v+b,0)
    logits=policy.logit[0]@v+policy.logit[1]
    times=policy.duration[0]@v+policy.duration[1]
    action=int(logits.argmax())
    dt=float(DT_MIN+(DT_MAX-DT_MIN)/(1+np.exp(-np.clip(times[action],-15,15))))
    return action,dt

def predict_action(policy,layout,pose):
    geo=layout if isinstance(layout,Geometry) else prepare(layout)
    action,dt=predict(observation(geo,pose),policy)
    l,r=m.wheel_speeds(1 if action==0 else 0,1 if action==1 else -1 if action==2 else 0)
    return l,r,dt

def parked(pose,target):
    # Exact containment/alignment test using the local rectangle frame.
    a=radians(target.angle)
    c,s=cos(a),sin(a)
    for f in (-m.LENGTH/2,m.LENGTH/2):
        for l in (-m.WIDTH/2,m.WIDTH/2):
            x,y=pose.point(f,l)
            dx,dy=x-target.x,y-target.y
            if abs(c*dx+s*dy)>m.ZONE_LENGTH/2 or abs(-s*dx+c*dy)>m.ZONE_WIDTH/2:
                return False
    return abs((pose.angle-target.angle+90)%180-90)<=m.TOLERANCE

def checked_step(pose,left,right,dt,geo):
    nxt=m.integrate(pose,left,right,dt)
    # Pure pivots and straight primitives envelope-proof fast path.
    if geo.clearance.line((pose.x,pose.y),(nxt.x,nxt.y)):
        return nxt,False
    return m.advance(pose,left,right,dt,geo.original)

def rollout_policy(layout,policy,max_steps=240,max_time=32):
    """Close the loop on simulator pose; stop or collision terminates the episode."""
    geo=prepare(layout)
    pose=layout.start
    rows=[]
    distance=seconds=0.
    status="timeout"
    if not m.clear(pose.body(),geo.original) or not m.clear(layout.target.zone(),geo.original):
        return {"status":"invalid_layout","transitions":[],"distance_cm":0.,"duration_s":0.}
    for _ in range(max_steps):
        # This terminal test is environment feedback, not control assistance.
        if parked(pose,layout.target):
            rows.append([*expert.pose_tuple(pose),0.,0.,DT_MAX,*expert.pose_tuple(pose)])
            seconds+=DT_MAX
            status="success"
            break
        left,right,dt=predict_action(policy,geo,pose)
        if not left and not right:
            status="premature_stop"
        nxt,hit=checked_step(pose,left,right,dt,geo)
        rows.append([*expert.pose_tuple(pose),left,right,dt,*expert.pose_tuple(nxt)])
        seconds+=dt
        distance+=hypot(nxt.x-pose.x,nxt.y-pose.y)
        pose=nxt
        if hit:
            status="collision"
            break
        if status=="premature_stop":
            break
        if seconds>=max_time:
            break
    return {"status":status,"transitions":rows,"distance_cm":distance,"duration_s":seconds}
