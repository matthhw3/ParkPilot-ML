"""Conservative grid A* and differential-drive rollout (centimetres, seconds, degrees)."""
from dataclasses import dataclass
from hashlib import sha256
from heapq import heappop, heappush
from math import atan2, ceil, degrees, hypot, radians
import json
import numpy as np
from shapely.geometry import box
import model as m

STEP = 8
MARGIN = hypot(m.LENGTH, m.WIDTH) / 2 + 0.6
DT = 0.16
NEIGHBORS = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]

@dataclass
class Layout:
    start: m.Pose
    target: m.Pose
    rects: list

    def metadata(self):
        return {"start": pose_tuple(self.start), "target": pose_tuple(self.target),
                "obstacles_xyxy_cm": self.rects}
    def fingerprint(self):
        # Only scene geometry (not car pose or render style) determines leakage.
        blob = json.dumps([pose_tuple(self.target), sorted(self.rects)], separators=(',', ':'))
        return sha256(blob.encode()).hexdigest()
    def obstacles(self):
        return [box(*r) for r in self.rects]

def pose_tuple(p):
    return [p.x, p.y, p.angle]

def angle_delta(a, b):
    return (b - a + 180) % 360 - 180

def generate_layout(rng, shifted=False):
    """Different obstacle density and destination orientations for shifted layouts."""
    a = lambda low, high: int(rng.integers(low, high))
    target = m.Pose(a(41,260), a(36,165), a(0,180) if shifted else int(rng.choice([0, 30, 60, 90, 120, 150])))
    for _ in range(100):
        start = m.Pose(a(25,276), a(25,176), a(0,360))
        if hypot(start.x - target.x, start.y - target.y) >= 70:
            break
    else:
        raise RuntimeError("Failed to place distant start")
    count = a(7, 12) if shifted else a(3, 7)
    rects = []
    zx0,zy0,zx1,zy1 = target.zone().bounds
    for _ in range(200):
        if len(rects) == count:
            break
        w, h = a(13,48), a(13,46)
        x, y = a(6,m.ROOM_W-w-5), a(6,m.ROOM_H-h-5)
        r = (x,y,x+w,y+h)
        if (not (x+w+4 <= zx0 or x-4 >= zx1 or y+h+4 <= zy0 or y-4 >= zy1) or
                (x-MARGIN <= start.x <= x+w+MARGIN and y-MARGIN <= start.y <= y+h+MARGIN) or
                any(not (x+w+2 <= bx0 or x-2 >= bx1 or y+h+2 <= by0 or y-2 >= by1)
                    for bx0,by0,bx1,by1 in rects)):
            continue
        rects.append(r)
    return Layout(start,target,rects)

class Clearance:
    """An enclosing vehicle disk, further overapproximated by expanded AABBs."""
    def __init__(self, rects):
        self.rects = [(x-MARGIN, y-MARGIN, X+MARGIN, Y+MARGIN) for x,y,X,Y in rects]

    def point(self, p):
        x,y=p
        return (MARGIN < x < m.ROOM_W-MARGIN and MARGIN < y < m.ROOM_H-MARGIN
                and not any(a<=x<=c and b<=y<=d for a,b,c,d in self.rects))

    def line(self, p, q):
        if not self.point(p) or not self.point(q):
            return False
        x,y=p
        dx,dy=q[0]-x,q[1]-y
        for a,b,c,d in self.rects:
            low,high=0.,1.
            for pos,delta,l,h in ((x,dx,a,c),(y,dy,b,d)):
                if abs(delta)<1e-12:
                    if not l<=pos<=h:
                        break
                else:
                    u,v=sorted(((l-pos)/delta,(h-pos)/delta))
                    low,high=max(low,u),min(high,v)
                    if low>high:
                        break
            else:
                return False
        return True

def plan(layout):
    """Find a centre path; heading is handled with explicit turn primitives."""
    s=(layout.start.x,layout.start.y)
    g=(layout.target.x,layout.target.y)
    clear=Clearance(layout.rects)
    if not clear.point(s) or not clear.point(g):
        return None, "clearance_rejected", 0
    if clear.line(s,g):
        return [s,g], "success", 0
    def neighbors(p):
        if p==s:
            x0,y0=round(s[0]/STEP)*STEP,round(s[1]/STEP)*STEP
            candidates=[(x0+i*STEP,y0+j*STEP) for i in range(-2,3) for j in range(-2,3)]
        else:
            candidates=[(p[0]+i*STEP,p[1]+j*STEP) for i,j in NEIGHBORS]
            if hypot(p[0]-g[0],p[1]-g[1]) <= STEP*2.5:
                candidates.append(g)
        return (q for q in candidates if q!=p and clear.line(p,q))
    score={s:0.}
    previous={}
    queue=[(hypot(s[0]-g[0],s[1]-g[1]),0.,s)]
    expanded=0
    while queue:
        _,cost,p=heappop(queue)
        if cost!=score[p]:
            continue
        if p==g:
            break
        expanded += 1
        for q in neighbors(p):
            d=cost+hypot(q[0]-p[0],q[1]-p[1])
            if d < score.get(q,float('inf')):
                score[q]=d
                previous[q]=p
                heappush(queue,(d+hypot(q[0]-g[0],q[1]-g[1]),d,q))
    else:
        return None,"no_path",expanded
    raw=[g]
    while raw[-1]!=s:
        raw.append(previous[raw[-1]])
    raw.reverse()
    path=[s]
    i=0
    while i<len(raw)-1:
        j=len(raw)-1
        while not clear.line(raw[i],raw[j]):
            j-=1
        path.append(raw[j])
        i=j
    return path,"success",expanded

def rollout(layout, path, exact_sampled=False):
    """Produce (pose, wheel speeds, dt, next pose); check geometry and final parking."""
    out=[]
    pose=layout.start
    blocks=layout.obstacles()
    margin=Clearance(layout.rects)
    assert m.clear(pose.body(),blocks) and m.clear(layout.target.zone(),blocks)
    def primitive(left,right,seconds):
        nonlocal pose
        n=max(1,ceil(seconds/DT))
        dt=seconds/n
        for _ in range(n):
            nxt=m.integrate(pose,left,right,dt)
            if exact_sampled:
                replay,hit=m.advance(pose,left,right,dt,blocks)
                if hit or hypot(replay.x-nxt.x,replay.y-nxt.y)>1e-6 or abs(angle_delta(replay.angle,nxt.angle))>1e-6:
                    raise AssertionError("Collision or inconsistent replay")
            out.append([*pose_tuple(pose),left,right,dt,*pose_tuple(nxt)])
            pose=nxt
    def pivot(target_angle):
        delta=angle_delta(pose.angle,target_angle)
        if abs(delta)>1e-8:
            l,r=m.wheel_speeds(0,1 if delta>0 else -1)
            primitive(l,r,abs(delta)/m.TURN)
    for q in path[1:]:
        dx,dy=q[0]-pose.x,q[1]-pose.y
        if hypot(dx,dy)<1e-8:
            continue
        if not margin.line((pose.x,pose.y),q):
            raise AssertionError("Uncertified swept volume")
        pivot(degrees(atan2(dy,dx)))
        primitive(m.SPEED,m.SPEED,hypot(dx,dy)/m.SPEED)
    f=layout.target.angle
    pivot(min((f,f+180),key=lambda a: abs(angle_delta(pose.angle,a))))
    primitive(0,0,DT)
    if not m.parking(pose,layout.target,True)[2]:
        raise AssertionError("Expert did not meet parking criterion")
    return out
