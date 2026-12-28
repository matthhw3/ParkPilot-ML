"""Procedural RGB camera plus registered semantic/instance annotations."""
from math import sin, cos, radians
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import box
import model as m

CLASSES={"0":"background","1":"car","2":"obstacle","3":"parking_zone"}
PALETTES=((185,190,174),(171,164,151),(202,205,204),(137,148,136),(123,119,126))

def render(layout, car, rng, shifted=False, width=320):
    h=round(width*2/3)
    yaw=radians(rng.uniform(-7,7) if shifted else rng.uniform(-3,3))
    tilt=rng.uniform(-.13,.13) if shifted else rng.uniform(-.045,.045)
    scale=rng.uniform(.78,.87) if shifted else rng.uniform(.87,.93)
    tr=rng.uniform(-.013,.013,2)
    def xy(pt):
        x,y=pt[0]-m.ROOM_W/2,m.ROOM_H/2-pt[1]
        a,b=cos(yaw)*x-sin(yaw)*y,sin(yaw)*x+cos(yaw)*y
        z=1+tilt*b/(m.ROOM_H/2)
        return (width*(.5+tr[0])+a/z*scale*width/m.ROOM_W,
                h*(.5+tr[1])+b/z*scale*width/m.ROOM_W)
    def polygon(shape):
        return [xy(pt) for pt in shape.exterior.coords]
    palette=np.array(PALETTES[int(rng.integers(len(PALETTES)))])
    base=np.clip(palette+rng.integers(-12,13,3),0,255).astype(int)
    rgb=Image.new("RGB",(width,h),tuple(map(int,base)))
    semantic=Image.new("L",(width,h))
    instances=Image.new("L",(width,h))
    d=ImageDraw.Draw(rgb); sm=ImageDraw.Draw(semantic); im=ImageDraw.Draw(instances)
    # Ground seams and texture; labels only describe visible modeled objects.
    if shifted or rng.random()<.42:
        for _ in range(int(rng.integers(3,12))):
            x,y=rng.uniform(0,width),rng.uniform(0,h)
            tint=tuple(map(int,np.clip(base+rng.integers(-23,21),0,255)))
            d.line([(0,y),(width,y+rng.uniform(-15,15))] if rng.random()<.65
                   else [(x,0),(x+rng.uniform(-15,15),h)],fill=tint,width=1)
    objs=[(3,layout.target.zone(),(int(rng.integers(31,74)),int(rng.integers(89,150)),int(rng.integers(175,238))))]
    for r in layout.rects:
        mu=int(rng.integers(40,127) if not shifted else rng.integers(29,169))
        objs.append((2,box(*r),tuple(map(int,np.clip(mu+rng.integers(-22,23,3),0,255)))))
    objs.append((1,car.body(),(int(rng.integers(169,254)),int(rng.integers(70,166)),int(rng.integers(13,74)))))
    for index,(cls,shape,color) in enumerate(objs,1):
        points=polygon(shape)
        if cls!=3:
            off=float(rng.uniform(1.2,4.7) if shifted else rng.uniform(.4,2.6))
            shadow=tuple(map(int,np.clip(base*.74,0,255)))
            d.polygon([(x+off,y+off*.55) for x,y in points],fill=shadow)
        d.polygon(points,fill=color)
        sm.polygon(points,fill=cls)
        im.polygon(points,fill=index)
        if cls==3:
            d.line(points,width=1,fill=tuple(min(c+28,255) for c in color))
        elif cls==2:
            x0,y0,x1,y1=shape.bounds
            d.line([xy((x0+2,y1-2)),xy((x1-2,y1-2))],fill=tuple(min(c+27,255) for c in color))
    points=[xy(car.point(m.LENGTH*a,m.WIDTH*b)) for a,b in ((.42,0),(.09,.21),(.09,-.21))]
    d.polygon(points,fill=(248,246,235))
    for side in (-1,1):
        wheel=m.Pose(*car.point(0,side*m.TRACK/2),car.angle)
        d.polygon(polygon(wheel.rectangle(8,1.8)),fill=(28,31,37))
    if rng.random() < (.63 if shifted else .28):
        rgb=rgb.filter(ImageFilter.GaussianBlur(float(rng.uniform(.35,1.08 if shifted else .63))))
    arr=np.asarray(rgb).astype(np.float32)
    xx=np.linspace(-1,1,width,dtype=np.float32)
    yy=np.linspace(-1,1,h,dtype=np.float32)
    strength=.15 if shifted else .09
    grad=1+rng.uniform(-strength,strength)*xx[None,:]+rng.uniform(-strength,strength)*yy[:,None]
    arr*=grad[:,:,None]*rng.uniform(.82,1.15)
    arr+=rng.normal(0,rng.uniform(1.8,6.0 if shifted else 3.7),(h,width,1)).astype(np.float32)
    rgb=Image.fromarray(np.clip(arr,0,255).astype(np.uint8))
    ia=np.asarray(instances)
    # Find exact visible-instance boxes efficiently in the registered mask.
    ys,xs=np.nonzero(ia)
    ids=ia[ys,xs]
    n=len(objs)+1
    lo_x=np.full(n,width); hi_x=np.zeros(n,int)
    lo_y=np.full(n,h); hi_y=np.zeros(n,int)
    np.minimum.at(lo_x,ids,xs); np.maximum.at(hi_x,ids,xs)
    np.minimum.at(lo_y,ids,ys); np.maximum.at(hi_y,ids,ys)
    if np.any(lo_x[1:]==width):
        raise AssertionError("Invisible synthetic object")
    boxes=[{"class_id":c,"instance_id":i,"xyxy_px":[int(lo_x[i]),int(lo_y[i]),int(hi_x[i])+1,int(hi_y[i])+1]}
           for i,(c,*_) in enumerate(objs,1)]
    return rgb,semantic,instances,boxes,{"car_xy_px":xy((car.x,car.y)),
         "car_front_xy_px":xy(car.point(m.LENGTH/2,0)),
         "target_xy_px":xy((layout.target.x,layout.target.y)),
         "camera_yaw_deg":degrees_safe(yaw),"camera_tilt":tilt}
def degrees_safe(rad):
    return rad*180/np.pi
