"""Render a stored layout and executed expert positions to a standalone SVG."""
import argparse
from html import escape
from pathlib import Path
from shapely.geometry import box
from dataset import episodes
import model as m

def draw(ep):
    scale=3
    width,height=m.ROOM_W*scale,m.ROOM_H*scale
    def pixel(x,y):
        return f"{x*scale:.2f},{height-y*scale:.2f}"
    def polygon(shape,color):
        points=" ".join(pixel(x,y) for x,y in shape.exterior.coords)
        return f'<polygon points="{points}" fill="{color}" />'
    car=m.Pose(*ep['start'])
    target=m.Pose(*ep['target'])
    paths=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#e9efeb"/>',polygon(target.zone(),'#3283ee')]
    paths.extend(polygon(box(*r),'#435750') for r in ep['obstacles_xyxy_cm'])
    if ep['transitions']:
        points=' '.join(pixel(r[0],r[1]) for r in ep['transitions'])
        paths.append(f'<polyline points="{points}" stroke="#9b4224" stroke-width="3" fill="none" />')
        paths.append(polygon(m.Pose(*ep['transitions'][-1][-3:]).body(),'#92dd8d'))
    paths.append(polygon(car.body(),'#eb9c2b'))
    label=escape(ep['layout_id']+' • '+ep['planner_status']+'  |  orange: start · green: parked · blue: goal')
    paths.extend([f'<text x="8" y="19" fill="#142520" font-size="13" font-family="sans-serif">{label}</text>','</svg>'])
    return '\n'.join(paths)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--layout')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    ep=next((e for e in episodes(a.archive,not a.layout) if a.layout is None or e['layout_id']==a.layout),None)
    if not ep:
        p.error('Layout not found')
    with a.out.open('x',encoding='utf-8') as f:
        f.write(draw(ep))
