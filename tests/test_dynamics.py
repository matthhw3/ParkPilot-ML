import unittest
from math import pi
from shapely.geometry import box
import model as m

class DrivingTests(unittest.TestCase):
    def test_straight(self):
        p = m.integrate(m.START,36,36,1)
        self.assertEqual(p,m.Pose(74,40))
        self.assertEqual(m.integrate(p,-36,-36,1),m.START)

    def test_pivot(self):
        p = m.integrate(m.START,*m.wheel_speeds(0,1),90/m.TURN)
        self.assertEqual((p.x,p.y),(38,40))
        self.assertAlmostEqual(p.angle,90)

    def test_arc(self):
        p = m.integrate(m.START,0,m.TRACK,pi/2)
        self.assertAlmostEqual(p.x,38+m.TRACK/2)
        self.assertAlmostEqual(p.y,40+m.TRACK/2)

    def test_rotating_corner(self):
        block = box(51,39,52,41)
        self.assertTrue(m.clear(m.START.body(),[block]))
        _,hit = m.advance(m.START,*m.wheel_speeds(0,1),90/m.TURN,[block])
        self.assertTrue(hit)

    def test_wall_and_thin_obstacle(self):
        self.assertTrue(m.advance(m.START,-36,-36,2,[])[1])
        self.assertTrue(m.advance(m.START,36,36,2,[box(60,20,60.1,60)])[1])

    def test_parking(self):
        zone = m.Pose(100,100,0)
        for angle,ok in [(0,True),(180,True),(359,True),(8,True),(9,False)]:
            self.assertEqual(m.parking(m.Pose(100,100,angle),zone,True)[2],ok)
        self.assertFalse(m.parking(zone,zone,False)[2])
        self.assertFalse(m.parking(m.Pose(110,100),zone,True)[2])

    def test_practice(self):
        p,hit = m.advance(m.START,36,36,197/36,[])
        self.assertFalse(hit)
        self.assertTrue(m.parking(p,m.Pose(235,40),True)[2])

    def test_obstacle_route(self):
        # Handwritten test sequence, independent of any future planner.
        p = m.START
        for distance,angle in [(128-38,90),(98-40,-90),(248-128,90),(151-98,-60)]:
            p,hit = m.advance(p,36,36,distance/36,m.BLOCKS)
            self.assertFalse(hit)
            p,hit = m.advance(p,*m.wheel_speeds(0,1 if angle>0 else -1),abs(angle)/m.TURN,m.BLOCKS)
            self.assertFalse(hit)
        self.assertTrue(m.parking(p,m.TARGET,True)[2])
