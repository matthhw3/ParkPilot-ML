"""NumPy color baseline and shared evaluation utilities (no torch needed)."""
import numpy as np
from PIL import Image
from dataset import VisionData
from time import perf_counter
CLASSES = ('background','car','obstacle','parking_zone')
PALETTE = np.array([[183,185,174],[218,112,42],[84,84,84],[52,122,209]], dtype=np.uint8)
SIZE = (128, 88)  # W,H (both divisible by 4)

def color_mask(rgb):
    # Fixed, interpretable thresholds, independent of test labels; adaptive background intensity.
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    lum=(r+g+b)/3
    mask=np.zeros(r.shape,dtype=np.uint8)
    mask[lum < np.median(lum)*.70]=2
    mask[(r-g>26)&(r-b>48)]=1
    mask[(b-r>30)&(b-g>18)]=3
    return mask


class Data:
    def __init__(self,path,size=SIZE):
        src=VisionData(path)
        n=len(src); w,h=size
        self.x=np.empty((n,h,w,3),np.uint8)
        self.y=np.empty((n,h,w),np.uint8)
        self.items=src.items
        for i in range(n):
            rgb,mask,_=src[i]
            self.x[i]=np.asarray(Image.fromarray(rgb).resize(size,Image.Resampling.BILINEAR))
            self.y[i]=np.asarray(Image.fromarray(mask).resize(size,Image.Resampling.NEAREST))
        src.close()


def update_stats(stats, pred, truth, item, scale=(1.,1.)):
    stats['conf']+=np.bincount((truth.reshape(-1)*4+pred.reshape(-1)).astype(np.int64),minlength=16).reshape(4,4)
    for k,cls,tag in ((1,'car','car_xy_px'),(3,'parking_zone','target_xy_px')):
        yy,xx=np.where(pred==k)
        if not len(xx): stats[cls+'_missing']+=1; continue
        # Error in native 320x213 camera pixel coordinates (not physical cm).
        x,y=(xx.mean()+.5)*scale[0]-.5,(yy.mean()+.5)*scale[1]-.5
        gx,gy=item[tag]
        stats[cls].append(float(np.hypot(x-gx,y-gy)))
    stats['n']+=1


def init_stats():
    return dict(conf=np.zeros((4,4),np.int64),car=[],parking_zone=[],car_missing=0,parking_zone_missing=0,n=0)


def summarize(s,time_ms):
    c=s['conf']; den=c.sum(1)+c.sum(0)-c.diagonal()
    iou=c.diagonal()/np.maximum(den,1)
    res={'images':s['n'],'iou':{k:float(v) for k,v in zip(CLASSES,iou)},'foreground_miou':float(iou[1:].mean()),
         'pixel_accuracy':float(c.trace()/c.sum()),'model_ms_per_image':time_ms,'confusion_matrix':c.tolist()}
    for cls in ('car','parking_zone'):
        err=s[cls]
        res[cls+'_center_mean_px']=float(np.mean(err)) if err else None
        res[cls+'_center_p90_px']=float(np.quantile(err,.9)) if err else None
        res[cls+'_missing_rate']=s[cls+'_missing']/s['n']
    return res


def eval_color(data):
    stats=init_stats(); seconds=0.
    for x,y,item in zip(data.x,data.y,data.items):
        t=perf_counter(); p=color_mask(x); seconds+=perf_counter()-t
        update_stats(stats,p,y,item,(item['width']/p.shape[1],item['height']/p.shape[0]))
    return summarize(stats,1000*seconds/len(data.y))



def main():
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result={'size_wh':SIZE,'runs':{'color':{}},'eda':{}}
    for split in ('train','val','test','ood'):
        d=Data(a.data/f'ParkPilot-{split}.zip')
        counts=np.bincount(d.y.reshape(-1),minlength=4)
        result['eda'][split]={'images':len(d.y),'layouts':len({x['layout_id'] for x in d.items}),
                              'pixel_counts':counts.tolist(),'pixel_fractions':(counts/counts.sum()).tolist()}
        if split!='train':
            result['runs']['color'][split]=eval_color(d)
        print(split,result['eda'][split],flush=True)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()
