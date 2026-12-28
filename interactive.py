"""Local browser workbench. Run python interactive.py from repository root."""
import argparse
import base64
import io
import json
import math
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import camera
import expert
import model as m

HERE = Path(__file__).resolve().parent


def parse_vector(value, n, name):
    if not isinstance(value, list) or len(value) != n:
        raise ValueError(f"{name} must have {n} coordinates")
    if any(isinstance(x, bool) or not isinstance(x, (int, float))
           or not math.isfinite(x) for x in value):
        raise ValueError(f"{name} must have finite numeric coordinates")
    return [float(x) for x in value]


def parse_layout(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a scene object")
    start = m.Pose(*parse_vector(data.get("start"), 3, "Car"))
    target = m.Pose(*parse_vector(data.get("target"), 3, "Parking zone"))
    raw = data.get("obstacles", [])
    if not isinstance(raw, list) or len(raw) > 30:
        raise ValueError("Use at most 30 obstacles")
    rects = []
    for item in raw:
        x0, y0, x1, y1 = parse_vector(item, 4, "Obstacle")
        if not (0 <= x0 < x1 <= m.ROOM_W and 0 <= y0 < y1 <= m.ROOM_H):
            raise ValueError("Obstacles must be inside the room with positive width and height")
        if any(max(x0,x) < min(x1,X) and max(y0,y) < min(y1,Y) for x,y,X,Y in rects):
            raise ValueError("Obstacles overlap. Use separate rectangles.")
        rects.append((x0, y0, x1, y1))
    start = m.Pose(start.x, start.y, start.angle % 360)
    target = m.Pose(target.x, target.y, target.angle % 180)
    layout = expert.Layout(start, target, rects)
    blocks = layout.obstacles()
    if not m.clear(start.body(), blocks):
        raise ValueError("Car overlaps a wall or obstacle. Move it to a clear starting position.")
    if not m.clear(target.zone(), blocks):
        raise ValueError("Parking zone overlaps a wall or obstacle. Move it to a clear position.")
    return layout


def summarize(layout, status, transitions, **extra):
    poses = [expert.pose_tuple(layout.start)] + [r[6:9] for r in transitions]
    length = sum(math.hypot(r[6]-r[0], r[7]-r[1]) for r in transitions)
    final = m.Pose(*poses[-1])
    # Report actual parking geometry independently of the controller result.
    inside, heading_error, parked = m.parking(final, layout.target, status == "success")
    return dict(status=status, transitions=transitions, poses=poses,
                duration_s=sum(r[5] for r in transitions), distance_cm=length,
                final_distance_cm=math.hypot(final.x-layout.target.x, final.y-layout.target.y),
                final_heading_error_deg=heading_error, inside_zone=bool(inside),
                parked=bool(parked), **extra)


def run_expert(layout):
    path, status, expanded = expert.plan(layout)
    if path is None:
        return summarize(layout, status, [], expanded=expanded)
    transitions = expert.rollout(layout, path, exact_sampled=True)
    return summarize(layout, "success", transitions, expanded=expanded)


@lru_cache(maxsize=4)
def policy_checkpoint(path, device):
    from navigation import load_policy
    return load_policy(path, device=device)


@lru_cache(maxsize=4)
def vision_checkpoint(path, device):
    from vision_ml import load_vision
    import torch
    if device == "cpu":
        torch.set_num_threads(2)
    return load_vision(path, device=device)


def png_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def camera_world_points(xs, ys, seed, shifted, width):
    """Inverse of camera.render's known fixed synthetic camera calibration.

    Calibration is regenerated from the setup seed, not estimated from labels.
    Input pixel coordinates originate exclusively from the model's mask.
    """
    rng = np.random.default_rng(seed)
    yaw = math.radians(rng.uniform(-7, 7) if shifted else rng.uniform(-3, 3))
    tilt = rng.uniform(-.13, .13) if shifted else rng.uniform(-.045, .045)
    scale = rng.uniform(.78, .87) if shifted else rng.uniform(.87, .93)
    tr = rng.uniform(-.013, .013, 2)
    h = round(width * 2 / 3)
    factor = scale * width / m.ROOM_W
    au = (xs - width*(.5+tr[0])) / factor
    bu = (ys - h*(.5+tr[1])) / factor
    z = 1 / (1 - tilt * bu / (m.ROOM_H/2))
    a, b = au*z, bu*z
    x = math.cos(yaw)*a + math.sin(yaw)*b
    y = -math.sin(yaw)*a + math.cos(yaw)*b
    return np.column_stack((x+m.ROOM_W/2, m.ROOM_H/2-y))


def component_pixels(mask, cls, minimum=12):
    """8-connected components; scipy is optional for a faster implementation."""
    binary = np.asarray(mask) == cls
    try:
        from scipy.ndimage import label
        labels, n = label(binary, np.ones((3, 3), dtype=np.uint8))
        ys, xs = np.nonzero(labels)
        values = labels[ys, xs]
        ids, sizes = np.unique(values, return_counts=True)
        return [(xs[values == i], ys[values == i]) for i, size in zip(ids, sizes)
                if size >= minimum]
    except ImportError:
        result = []
        while binary.any():
            first = np.flatnonzero(binary.ravel())[0]
            y, x = divmod(first, binary.shape[1])
            binary[y,x] = False
            pending = [(y,x)]
            points = []
            while pending:
                y,x = pending.pop()
                points.append((y,x))
                for u in range(max(0,y-1), min(binary.shape[0],y+2)):
                    for v in range(max(0,x-1), min(binary.shape[1],x+2)):
                        if binary[u,v]:
                            binary[u,v] = False
                            pending.append((u,v))
            if len(points) >= minimum:
                arr = np.asarray(points)
                result.append((arr[:,1], arr[:,0]))
        return result


def geometry_fit(points):
    center = points.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov(points.T))
    axis = vecs[:,-1]
    return center, axis


def estimate_scene(rgb, mask, seed, shifted=False, static=None, previous=None):
    """Extract geometry from semantic predictions, using no true poses/obstacles."""
    width = rgb.width
    if np.shape(mask) != (rgb.height, width):
        raise ValueError("Vision mask dimensions disagree with input")
    def world(xs, ys):
        return camera_world_points(xs, ys, seed, shifted, width)
    def largest(cls):
        parts = component_pixels(mask, cls)
        if not parts:
            raise ValueError(f"Missing {camera.CLASSES[str(cls)]} in segmentation")
        return max(parts, key=lambda p: len(p[0]))
    xs, ys = largest(1)
    points = world(xs, ys)
    center, axis = geometry_fit(points)
    # The rendered vehicle has a bright arrow on the front. Within the detected
    # vehicle region, use high, low-saturation brightness to infer forward/back.
    # Fill holes such as the front marker, intentionally excluded by a color mask.
    from shapely.geometry import MultiPoint
    from PIL import Image, ImageDraw
    hull = MultiPoint(np.column_stack((xs, ys))).convex_hull
    if hull.geom_type == "Polygon":
        support = Image.new("1", rgb.size)
        ImageDraw.Draw(support).polygon(list(hull.exterior.coords), fill=1)
        ys, xs = np.nonzero(np.asarray(support))
    pixels = world(xs, ys)
    colors = np.asarray(rgb)[ys, xs].astype(float)
    gray = colors.mean(axis=1)
    saturation = colors.max(axis=1) - colors.min(axis=1)
    weights = np.maximum(gray - 157, 0) * np.maximum(1 - saturation/60, 0)
    front_score = np.sum((pixels-center) @ axis * weights)
    if abs(front_score) < 1e-6:
        if previous is None:
            raise ValueError("Could not resolve car orientation from camera marker")
        direction = np.array([math.cos(math.radians(previous.angle)),
                              math.sin(math.radians(previous.angle))])
        if axis @ direction < 0:
            axis = -axis
    elif front_score < 0:
        axis = -axis
    car = m.Pose(*map(float, center), math.degrees(math.atan2(axis[1], axis[0]))%360)
    if static is not None:
        return car, static
    xs, ys = largest(3)
    points = world(xs, ys)
    goal_center, goal_axis = geometry_fit(points)
    target = m.Pose(*map(float, goal_center),
                    math.degrees(math.atan2(goal_axis[1], goal_axis[0]))%180)
    rects = []
    for xs, ys in component_pixels(mask, 2, minimum=22):
        points = world(xs, ys)
        lo, hi = np.min(points, axis=0), np.max(points, axis=0)
        # Ignore tiny islands; only rectangular, room-scale objects were
        # supported by the simulator's source data.
        if np.min(hi-lo) >= 5:
            rects.append((max(0.,float(lo[0])), max(0.,float(lo[1])),
                          min(float(m.ROOM_W),float(hi[0])),
                          min(float(m.ROOM_H),float(hi[1]))))
    return car, expert.Layout(car, target, rects)


def run_vision(layout, policy, vision, seed=72, shifted=False, max_steps=240, include_preview=True, segmentation="unet"):
    """Closed loop on predicted camera geometry, ground-truth collision checks only."""
    from navigation import predict_action, prepare, checked_step
    if segmentation == "unet":
        from vision_ml import predict_mask
        segment = lambda rgb: predict_mask(vision, rgb)
    elif segmentation == "color":
        from vision_data import color_mask, SIZE
        from PIL import Image
        def segment(rgb):
            # Same input size as the published baseline experiment.
            small = np.asarray(rgb.resize(SIZE, Image.Resampling.BILINEAR))
            return np.asarray(Image.fromarray(color_mask(small)).resize(rgb.size, Image.Resampling.NEAREST))
    else:
        raise ValueError("Unknown segmentation method")
    from PIL import Image
    import time
    start_time = time.perf_counter()
    transitions = []
    pose = layout.start
    static = previous = None
    first_camera = first_mask = None
    palette = np.array([[43,51,63],[244,151,90],[121,137,156],[61,154,235]], dtype=np.uint8)
    status = "timeout"
    detail = None
    elapsed = 0.0
    true_geometry = prepare(layout)
    inferred_geometry = None
    for step in range(max_steps):
        if elapsed >= 32:
            break
        try:
            rgb, *_ = camera.render(layout, pose, np.random.default_rng(seed), shifted=shifted)
            mask = segment(rgb)
            if step == 0 and include_preview:
                first_camera, first_mask = png_url(rgb), png_url(Image.fromarray(palette[mask]))
            observed, static = estimate_scene(rgb, mask, seed, shifted, static, previous)
            previous = observed
            if inferred_geometry is None:
                inferred_geometry = prepare(static)
            # Stop using predicted state, not the simulator's true pose.
            if m.parking(observed, static.target, True)[2]:
                left, right, dt = 0., 0., .16
            else:
                left, right, dt = map(float, predict_action(policy, inferred_geometry, observed))
            if not all(map(math.isfinite, (left,right,dt))) or not (0 < dt <= 2):
                raise ValueError("Controller produced invalid wheel commands")
        except (ValueError, AssertionError) as exc:
            status, detail = "perception_failure", str(exc)
            break
        nxt, hit = checked_step(pose, left, right, dt, true_geometry)
        elapsed += dt
        transitions.append([*expert.pose_tuple(pose),left,right,dt,*expert.pose_tuple(nxt)])
        pose = nxt
        if hit:
            status = "collision"
            break
        stopped = max(abs(left),abs(right)) <= 1e-3
        if stopped:
            status = "success" if m.parking(pose, layout.target, True)[2] else "premature_stop"
            break
    return summarize(layout, status, transitions, camera=first_camera, mask=first_mask,
                     detail=detail, computation_s=time.perf_counter()-start_time,
                     camera_seed=seed, shifted=shifted, segmentation=segmentation)


class Workbench:
    def __init__(self, policy_path, vision_path, device):
        self.policy_path = Path(policy_path)
        self.vision_path = Path(vision_path)
        self.device = device

    def config(self):
        return {"default": {"start": expert.pose_tuple(m.START),
                            "target": expert.pose_tuple(m.TARGET),
                            "obstacles": [list(b.bounds) for b in m.BLOCKS]},
                "available":{"expert": True, "policy":self.policy_path.is_file(),
                             "color":self.policy_path.is_file(),
                             "vision":self.policy_path.is_file() and self.vision_path.is_file()},
                "room": [m.ROOM_W,m.ROOM_H], "car": [m.LENGTH,m.WIDTH],
                "zone": [m.ZONE_LENGTH,m.ZONE_WIDTH]}

    def run(self, data):
        layout = parse_layout(data)
        mode = data.get("mode","expert")
        if mode == "expert":
            return run_expert(layout)
        if mode not in ("policy","vision","color"):
            raise ValueError("Unknown control mode")
        if not self.policy_path.is_file():
            raise ValueError(f"Policy checkpoint unavailable; train or supply --policy {self.policy_path.name}")
        policy = policy_checkpoint(str(self.policy_path),"cpu")
        if mode == "policy":
            from navigation import rollout_policy
            result = rollout_policy(layout,policy)
            return summarize(layout,result["status"],result["transitions"])
        if mode == "vision" and not self.vision_path.is_file():
            raise ValueError(f"Vision checkpoint unavailable; train or supply --vision {self.vision_path.name}")
        seed = data.get("camera_seed",72)
        if not isinstance(seed,int) or not (0 <= seed < 2**32):
            raise ValueError("Camera seed must be an integer from 0 through 2^32-1")
        vision = vision_checkpoint(str(self.vision_path),self.device) if mode == "vision" else None
        return run_vision(layout, policy, vision, seed=seed, shifted=bool(data.get("shifted",False)),
                          segmentation="unet" if mode == "vision" else "color")


def handler(workbench):
    class Handler(BaseHTTPRequestHandler):
        def send_content(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(body)

        def reply_json(self,data,status=200):
            self.send_content(json.dumps(data, allow_nan=False).encode(),"application/json",status)

        def do_GET(self):
            if self.path == "/":
                self.send_content((HERE/"workbench.html").read_bytes(),"text/html; charset=utf-8")
            elif self.path == "/config":
                self.reply_json(workbench.config())
            else:
                self.reply_json({"error":"Not found"},404)

        def do_POST(self):
            if self.path != "/run":
                return self.reply_json({"error":"Not found"},404)
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected JSON request")
                origin = self.headers.get("Origin")
                if origin is not None and origin != "http://" + self.headers.get("Host",""):
                    raise ValueError("Run requests must originate from this local workbench")
                n = int(self.headers.get("Content-Length","0"))
                if not 0 < n <= 64_000:
                    raise ValueError("Invalid scene request size")
                data = json.loads(self.rfile.read(n))
                result = workbench.run(data)
                self.reply_json(result)
            except (ValueError, TypeError, ImportError) as exc:
                self.reply_json({"error":str(exc)},400)
            except Exception as exc:
                self.log_error("Simulation failure: %s", exc)
                self.reply_json({"error":f"Simulation failed: {exc}"},500)
    return Handler


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("--port",type=int,default=8765)
    parse.add_argument("--policy",default="navigation-results/navigation_policy.json.gz",help="portable learned policy checkpoint")
    parse.add_argument("--vision",default="vision-results/random_100.pt",help="segmentation checkpoint")
    parse.add_argument("--device",default="cpu",help="vision inference device (cpu or cuda)")
    args = parse.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1",args.port),handler(Workbench(args.policy,args.vision,args.device)))
    print(f"Open http://127.0.0.1:{args.port} in your browser",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nWorkbench stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
