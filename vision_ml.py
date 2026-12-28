"""ParkPilot semantic segmentation, grouped data-scale and photometric ablation.

Run: python vision_ml.py --data ../dataset --out vision-results --epochs 3
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from dataset import VisionData
import torch
from torch import nn
from torch.nn import functional as F

from vision_data import CLASSES, PALETTE, SIZE, Data, init_stats, update_stats, summarize, eval_color


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())


class UNet(nn.Module):
    def __init__(self, base=8, size=SIZE):
        super().__init__()
        self.size=tuple(size)
        self.e1=block(3,base); self.e2=block(base,base*2)
        self.bridge=block(base*2,base*4)
        self.d2=block(base*6,base*2); self.d1=block(base*3,base)
        self.head=nn.Conv2d(base,4,1)

    def forward(self,x):
        a=self.e1(x); b=self.e2(F.max_pool2d(a,2)); c=self.bridge(F.max_pool2d(b,2))
        d=self.d2(torch.cat((F.interpolate(c,size=b.shape[2:],mode='nearest'),b),dim=1))
        return self.head(self.d1(torch.cat((F.interpolate(d,size=a.shape[2:],mode='nearest'),a),dim=1)))


def load_vision(path,device='cpu'):
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    model=UNet(checkpoint['base'],checkpoint['size']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()


@torch.inference_mode()
def predict_mask(model, image):
    image=Image.fromarray(image) if isinstance(image,np.ndarray) else image
    image=image.convert('RGB')
    x=np.asarray(image.resize(model.size,Image.Resampling.BILINEAR)).copy()
    xx=torch.from_numpy(x).permute(2,0,1).unsqueeze(0).to(next(model.parameters()).device).float()/255
    pred=model(xx).argmax(1)[0].cpu().numpy().astype(np.uint8)
    return np.asarray(Image.fromarray(pred).resize(image.size,Image.Resampling.NEAREST))


def seed_all(seed,threads):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.inference_mode()
def evaluate(model,data,batch,device):
    model.eval(); stats=init_stats(); seconds=0.
    for lo in range(0,len(data.y),batch):
        x=torch.from_numpy(data.x[lo:lo+batch]).to(device).permute(0,3,1,2).float()/255
        t=perf_counter(); out=model(x).argmax(1).cpu().numpy().astype(np.uint8); seconds+=perf_counter()-t
        for i,p in enumerate(out,lo):
            item=data.items[i]; scale=(item['width']/p.shape[1],item['height']/p.shape[0])
            update_stats(stats,p,data.y[i],item,scale)
    return summarize(stats,1000*seconds/len(data.y))


def train(train_data,val,indices,clean,args,device,output):
    seed_all(args.seed,args.threads)
    model=UNet(args.base,SIZE).to(device); opt=torch.optim.AdamW(model.parameters(),lr=.002)
    weights=torch.tensor([.35,3.,1.,3.],device=device)
    rng=np.random.default_rng(args.seed)
    best=-1.; history=[]
    for epoch in range(args.epochs):
        model.train(); loss_sum=0.; t=perf_counter()
        ii=rng.permutation(indices)
        for lo in range(0,len(ii),args.batch):
            ix=ii[lo:lo+args.batch]
            y=train_data.y[ix]
            if clean:
                x=PALETTE[y] # controlled simplified palette, same geometry; no texture/noise/shadows.
            else: x=train_data.x[ix]
            x=torch.from_numpy(x).to(device).permute(0,3,1,2).float()/255
            y=torch.from_numpy(y.astype(np.int64)).to(device)
            opt.zero_grad(set_to_none=True)
            logits=model(x)
            loss=F.cross_entropy(logits,y,weight=weights)
            loss.backward(); opt.step()
            loss_sum+=float(loss.detach())*len(ix)
        metrics=evaluate(model,val,args.eval_batch,device)
        score=metrics['foreground_miou']
        history.append(dict(epoch=epoch+1,loss=loss_sum/len(ii),val_foreground_miou=score,seconds=perf_counter()-t))
        print(output.stem,history[-1],flush=True)
        if score>best:
            best=score
            torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},base=args.base,size=SIZE,
                            seed=args.seed,epoch=epoch+1,clean=clean),output)
    return load_vision(output,device),history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=3); p.add_argument('--base',type=int,default=8)
    p.add_argument('--batch',type=int,default=32); p.add_argument('--eval-batch',type=int,default=32)
    p.add_argument('--seed',type=int,default=267); p.add_argument('--threads',type=int,default=2)
    p.add_argument('--device',default='auto'); p.add_argument('--only',nargs='+',choices=['color','random_10','random_25','random_50','random_100','clean_100'])
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    seed_all(args.seed,args.threads)
    print('device',device,'size',SIZE,'threads',args.threads,flush=True)
    data={}
    for split in ('train','val','test','ood'):
        data[split]=Data(args.data/f'ParkPilot-{split}.zip')
    train_data=data['train']
    layouts=sorted({item['layout_id'] for item in train_data.items})
    rng=np.random.default_rng(args.seed); layout_order=rng.permutation(layouts)
    manifest=json.loads((args.data/'manifest.json').read_text())
    result_path=args.out/'vision_metrics.json'
    result=json.loads(result_path.read_text()) if result_path.exists() and args.only else {
        'config':{'seed':args.seed,'epochs':args.epochs,'base':args.base,'batch':args.batch,'threads':args.threads,
            'device':str(device),'size_wh':SIZE,'torch':str(torch.__version__),'dataset_manifest':manifest},
        'classes':CLASSES,'runs':{},'eda':{}}
    for split,d in data.items():
        counts=np.bincount(d.y.reshape(-1),minlength=4)
        result['eda'][split]={'images':len(d.y),'layouts':len({x['layout_id'] for x in d.items}),
                              'pixel_counts':counts.tolist(),'pixel_fractions':(counts/counts.sum()).tolist()}
    def write():
        result_path.write_text(json.dumps(result,indent=2)+'\n')
    if not args.only or 'color' in args.only:
        result['runs']['color']={split:eval_color(data[split]) for split in ('val','test','ood')}
        print('color',result['runs']['color'],flush=True); write()
    for label,frac in [('random_10',.1),('random_25',.25),('random_50',.5),('random_100',1.),('clean_100',1.)]:
        if args.only and label not in args.only: continue
        chosen=set(layout_order[:int(round(len(layouts)*frac))])
        indices=np.array([i for i,x in enumerate(train_data.items) if x['layout_id'] in chosen])
        model,history=train(train_data,data['val'],indices,label.startswith('clean'),args,device,args.out/f'{label}.pt')
        run={split:evaluate(model,data[split],args.eval_batch,device) for split in ('val','test','ood')}
        run.update(training_layouts=len(chosen),training_images=len(indices),layout_ids=sorted(chosen),training_history=history)
        result['runs'][label]=run; write()
        print(label,[(s,run[s]['foreground_miou']) for s in ('val','test','ood')],flush=True)
if __name__=='__main__': main()
