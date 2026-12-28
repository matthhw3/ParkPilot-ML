"""Independent structural, integrity and dynamics audit of generated split ZIPs."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import hypot
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image,ImageDraw
import expert
import model as m
from generate import sha_file

def read_jsonl(z,name):
    return [json.loads(l) for l in z.read(name).splitlines()]
def near(a,b):
    return hypot(a.x-b.x,a.y-b.y)<1e-7 and abs(expert.angle_delta(a.angle,b.angle))<1e-7
def validate(root, preview=None):
    manifest=json.loads((root/"manifest.json").read_text())
    geometries=set()
    ids=set()
    image_hashes=set()
    tiles=[]
    summary={}
    for split,stats in manifest["splits"].items():
        path=root/stats["archive"]
        assert stats["sha256"]==sha_file(path)
        counts=Counter()
        with ZipFile(path) as z:
            episodes={e["layout_id"]:e for e in read_jsonl(z,"episodes.jsonl")}
            assert len(episodes)==stats["layouts"]
            for lid,ep in episodes.items():
                assert ep["split"]==split and lid not in ids
                ids.add(lid)
                layout=expert.Layout(m.Pose(*ep["start"]),m.Pose(*ep["target"]),ep["obstacles_xyxy_cm"])
                fingerprint=layout.fingerprint()
                assert fingerprint==ep["geometry_fingerprint"] and fingerprint not in geometries
                geometries.add(fingerprint)
                steps=ep["transitions"]
                counts[ep["planner_status"]] += 1
                if not steps:
                    assert ep["planner_status"]!="success"
                    continue
                assert ep["planner_status"]=="success"
                clear=expert.Clearance(layout.rects)
                pose=layout.start
                for row in steps:
                    prior=m.Pose(*row[:3]); final=m.Pose(*row[6:])
                    l,r,dt=row[3:6]
                    assert near(pose,prior) and 0<dt<=expert.DT+1e-9
                    assert (abs(l-r)<1e-10 or abs(l+r)<1e-10)
                    assert near(m.integrate(prior,l,r,dt),final)
                    assert clear.line((prior.x,prior.y),(final.x,final.y))
                    pose=final
                assert steps[-1][3:5]==[0,0] and m.parking(pose,layout.target,True)[2]
                counts["transitions"]+=len(steps)
            samples=read_jsonl(z,"samples.jsonl")
            counts["images"]=len(samples)
            assert counts["images"]==stats["images"] and counts["transitions"]==stats["transitions"]
            assert all(counts[k]==v for k,v in stats["planner_status"].items())
            assert len({s["sample_id"] for s in samples})==len(samples)
            assert Counter(s["layout_id"] for s in samples)=={i:manifest["frames_per_layout"] for i in episodes}
            assert len(z.namelist())==3*len(samples)+3
            for i,s in enumerate(samples):
                assert s["split"]==split and s["layout_id"] in episodes
                blob=z.read(s["rgb"])
                h=sha256(blob).hexdigest()
                assert h==s["rgb_sha256"] and h not in image_hashes
                image_hashes.add(h)
                rgb=Image.open(BytesIO(blob))
                rgb.load()
                assert rgb.mode=="RGB" and rgb.size==(s["width"],s["height"])
                sem=np.asarray(Image.open(BytesIO(z.read(s["semantic_mask"]))))
                inst=np.asarray(Image.open(BytesIO(z.read(s["instance_mask"]))))
                assert sem.shape==inst.shape==(s["height"],s["width"])
                assert set(np.unique(sem))=={0,1,2,3}
                ep=episodes[s["layout_id"]]
                n=len(s["boxes"])
                assert n==len(ep["obstacles_xyxy_cm"])+2
                lookup=np.zeros(n+1,dtype=np.uint8)
                ys,xs=np.nonzero(inst)
                obj=inst[ys,xs]
                lowsx=np.full(n+1,s["width"]); lowsy=np.full(n+1,s["height"])
                highsx=np.zeros(n+1,int); highsy=np.zeros(n+1,int)
                np.minimum.at(lowsx,obj,xs); np.minimum.at(lowsy,obj,ys)
                np.maximum.at(highsx,obj,xs); np.maximum.at(highsy,obj,ys)
                for b in s["boxes"]:
                    j=b["instance_id"]
                    lookup[j]=b["class_id"]
                    assert b["xyxy_px"]==[lowsx[j],lowsy[j],highsx[j]+1,highsy[j]+1]
                assert np.array_equal(lookup[inst],sem)
                if preview and i in (0,len(samples)//2):
                    pal=np.array([[33,40,46],[239,141,59],[96,157,149],[77,132,223]],dtype=np.uint8)
                    tiles.append((split,rgb.copy(),Image.fromarray(pal[sem])))
        summary[split]=dict(counts)
    if preview:
        im=Image.new("RGB",(640,4*236+40),"#182c32")
        draw=ImageDraw.Draw(im)
        draw.text((12,10),"ParkPilot synthetic image previews | RGB left, class mask right",fill="white")
        for k,(split,img,mask) in enumerate(tiles):
            col,row=k%2,k//2
            x,y=col*320,row*236+38
            draw.text((x+5,y),split.upper(),fill="white")
            im.paste(img.resize((157,106)),(x+3,y+20))
            im.paste(mask.resize((157,106),Image.Resampling.NEAREST),(x+160,y+20))
        im.crop((0,0,640,38+4*236-102)).save(preview)
    return summary
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("--preview",type=Path)
    a=p.parse_args()
    print(json.dumps(validate(a.dataset,a.preview),indent=2))
