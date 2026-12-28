"""World units are centimeters, seconds and degrees. Positive angles turn left."""
from dataclasses import dataclass
from math import radians, degrees, sin, cos, hypot, ceil
from shapely.geometry import Polygon, box

# Edit these values and restart. Body dimensions include the wheels.
ROOM_W, ROOM_H = 300, 200
LENGTH, WIDTH = 24, 16
TRACK = 13                 # distance between left and right wheel centers
ZONE_LENGTH, ZONE_WIDTH = 40, 29
TOLERANCE = 8              # degrees either side of the long axis
SPEED = 36                 # cm/s
TURN = 95                  # degrees/s
ROOM = box(0, 0, ROOM_W, ROOM_H)

@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    angle: float = 0

    def point(self, forward, left):
        """Convert a body-relative point to world coordinates."""
        t = radians(self.angle)
        return (self.x + forward*cos(t) - left*sin(t),
                self.y + forward*sin(t) + left*cos(t))

    def rectangle(self, length, width):
        a, b = length/2, width/2
        return Polygon([self.point(i,j) for i,j in [(a,b),(a,-b),(-a,-b),(-a,b)]])

    def body(self):
        return self.rectangle(LENGTH, WIDTH)

    def zone(self):
        return self.rectangle(ZONE_LENGTH, ZONE_WIDTH)

START = Pose(38, 40)
TARGET = Pose(248, 151, 30)
BLOCKS = [box(73,74,106,109), box(149,25,168,68),
          box(173,112,198,166), box(50,148,94,175), box(236,59,270,76)]

def clear(shape, blocks):
    return ROOM.contains_properly(shape) and not any(shape.intersects(b) for b in blocks)

def wheel_speeds(drive, turn, slow=False):
    """Convert keyboard commands (-1, 0, 1) into signed wheel speeds."""
    v = SPEED * drive
    difference = TRACK * radians(TURN) * turn / 2
    scale = 0.25 if slow else 1
    return (v-difference)*scale, (v+difference)*scale

def integrate(pose, left, right, dt):
    """Exact circular arc for constant wheel speeds, including straight motion."""
    distance = (right + left) * dt / 2
    rotation = (right - left) * dt / TRACK
    half = rotation/2
    chord = distance * (sin(half)/half if half else 1)
    mid = radians(pose.angle) + half
    return Pose(pose.x + chord*cos(mid), pose.y + chord*sin(mid),
                (pose.angle + degrees(rotation)) % 360)

def advance(pose, left, right, dt, blocks):
    """Sample closely enough that any corner travels at most 0.2 cm per step."""
    speed = abs(left+right)/2 + abs(right-left)/TRACK * hypot(LENGTH, WIDTH)/2
    steps = max(1, ceil(speed*dt/0.2))
    for _ in range(steps):
        candidate = integrate(pose, left, right, dt/steps)
        if not clear(candidate.body(), blocks):
            return pose, True
        pose = candidate
    return pose, False

def parking(pose, target, stopped):
    inside = target.zone().covers(pose.body())
    error = abs((pose.angle - target.angle + 90) % 180 - 90)
    return inside, error, inside and error <= TOLERANCE and stopped
