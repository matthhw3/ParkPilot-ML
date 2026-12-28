"""Generate deterministic split ZIPs and a manifest, without a GUI or GPU."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from math import hypot
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo
import numpy as np
import camera
import expert
import model as m

SPLITS=("train","val","test","ood")
COLUMNS="x_cm y_cm heading_deg left_cm_s right_cm_s dt_s next_x_cm next_y_cm next_heading_deg".split()

def encoded(im, fmt, **kw):
    data=BytesIO()
    im.save(data,format=fmt,**kw)
    return data.getvalue()

def jsonl(rows):
    return ''.join(json.dumps(line,separators=(',',':'),allow_nan=False)+'\n' for line in rows)

def render_layout(args):
    seed,split,i,frames,width,interval=args
    rng=np.random.default_rng(np.random.SeedSequence([seed, SPLITS.index(split), i]))
    layout=expert.generate_layout(rng,split=="ood")
    route,status,expanded=expert.plan(layout)
    audit=bool(route and interval and i%interval==0)
    rows=expert.rollout(layout,route,exact_sampled=audit) if route else []
    poses=[m.Pose(*r[:3]) for r in rows]+([m.Pose(*rows[-1][-3:])] if rows else [layout.start])
    poses=list(dict.fromkeys(poses))
    if len(poses)>=frames:
        chosen=np.linspace(0,len(poses)-1,frames,dtype=int)
    else:
        # Don't inflate the number of images by duplicating difficult scene poses.
        # Alternative safe camera poses provide CV coverage even for no-path layouts.
        while len(poses)<frames:
            p=m.Pose(float(rng.uniform(17,m.ROOM_W-17)),float(rng.uniform(17,m.ROOM_H-17)),float(rng.uniform(0,360)))
            if m.clear(p.body(),layout.obstacles()) and not p.body().intersects(layout.target.zone()):
                poses.append(p)
        chosen=np.arange(frames)
    lid=f"{split}-{i:05}"
    out=[]
    imgrows=[]
    for j,k in enumerate(chosen):
        p=poses[k]
        image,mask,instances,boxes,loc=camera.render(layout,p,rng,split=="ood",width)
        key=f"{lid}-{j:02}"
        files=[f"images/{key}.jpg",f"masks/{key}.png",f"instances/{key}.png"]
        blobs=[encoded(image,"JPEG",quality=87),encoded(mask,"PNG",compress_level=3),encoded(instances,"PNG",compress_level=3)]
        out.extend(zip(files,blobs))
        imgrows.append(dict(sample_id=key,layout_id=lid,split=split,rgb=files[0],semantic_mask=files[1],
            instance_mask=files[2],boxes=boxes,car_pose_cm_deg=expert.pose_tuple(p),width=image.width,height=image.height,
            rgb_sha256=sha256(blobs[0]).hexdigest(),**loc))
    episode=dict(layout_id=lid,split=split,geometry_fingerprint=layout.fingerprint(),**layout.metadata(),
       planner_status=status,expanded_nodes=expanded,route_xy_cm=route,independent_collision_audit=audit,
       transitions=rows,path_length_cm=round(sum(hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(route,route[1:])),4) if route else None)
    return episode,imgrows,out

def write(z,name,body,compressed=False):
    zi=ZipInfo(name)
    zi.compress_type=ZIP_DEFLATED if compressed else ZIP_STORED
    z.writestr(zi,body)

def sha_file(path):
    with path.open('rb') as f:
        return sha256_file_stream(f)
def sha256_file_stream(f):
    s=sha256()
    while b:=f.read(1024*1024):
        s.update(b)
    return s.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=78103)
    p.add_argument("--layouts",type=int,nargs=4,metavar=("TRAIN","VAL","TEST","OOD"),default=[700,150,150,250])
    p.add_argument("--frames",type=int,default=12)
    p.add_argument("--width",type=int,default=320)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--audit-every",type=int,default=12,help="Replay every Nth successful layout with original collision dynamics (0 disables)")
    a=p.parse_args()
    if not (a.seed>=0 and min(a.layouts)>0 and 1<=a.frames<=100 and 192<=a.width<=1024 and a.workers>=1 and a.audit_every>=0):
        p.error("Use nonnegative seed/audit, positive layouts/workers, 1–100 frames and 192–1024 width")
    a.out.mkdir(parents=True,exist_ok=False)
    y=dict(version="parkpilot-ml-v1",seed=a.seed,frames_per_layout=a.frames,image_width=a.width,
           image_height=round(a.width*2/3), audit_every=a.audit_every,classes=camera.CLASSES,
           transition_columns=COLUMNS,world=dict(width_cm=m.ROOM_W,height_cm=m.ROOM_H,car_length_cm=m.LENGTH,
           car_width_cm=m.WIDTH,track_cm=m.TRACK,parking_tolerance_deg=m.TOLERANCE),splits={})
    fingerprints=set()
    hashes=set()
    with ProcessPoolExecutor(max_workers=a.workers) as executor:
        for split,count in zip(SPLITS,a.layouts):
            path=a.out/f"ParkPilot-{split}.zip"
            examples,episodes=[],[]
            statuses=Counter()
            transitions=audited=0
            with ZipFile(path,"w") as z:
                params=((a.seed,split,i,a.frames,a.width,a.audit_every) for i in range(count))
                iterator=map(render_layout,params) if a.workers==1 else executor.map(render_layout,params,chunksize=2)
                for episode,imgrows,files in iterator:
                    if episode["geometry_fingerprint"] in fingerprints:
                        raise AssertionError("Repeated scene geometry")
                    fingerprints.add(episode["geometry_fingerprint"])
                    for row in imgrows:
                        if row["rgb_sha256"] in hashes:
                            raise AssertionError("Duplicate RGB image")
                        hashes.add(row["rgb_sha256"])
                    for name,blob in files:
                        write(z,name,blob)
                    examples.extend(imgrows)
                    episodes.append(episode)
                    statuses[episode["planner_status"]] += 1
                    transitions+=len(episode["transitions"])
                    audited+=episode["independent_collision_audit"]
                write(z,"samples.jsonl",jsonl(examples),True)
                write(z,"episodes.jsonl",jsonl(episodes),True)
                write(z,"schema.json",json.dumps({"classes":camera.CLASSES,"transition_columns":COLUMNS,"split":split},indent=2),True)
            y["splits"][split]=dict(layouts=count,images=len(examples),transitions=transitions,
                               planner_status=dict(statuses), independent_collision_audits=audited,
                               archive=path.name, archive_bytes=path.stat().st_size,sha256=sha_file(path))
            print(split,y["splits"][split],flush=True)
    (a.out/"manifest.json").write_text(json.dumps(y,indent=2)+'\n',encoding='utf8')
if __name__=="__main__":
    main()
