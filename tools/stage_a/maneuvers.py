#!/usr/bin/env python3
"""Stage A scripted manoeuvres for Shadow in a Stage A world.  DRAFT: written, NOT run.

    maneuvers.py plan  <obj> [M]        print each manoeuvre as waypoints + the clearance of its path to the room_1 walls (reads files only)
    maneuvers.py check                  with the bridge up: drive 0.25 m forward and print the heading convention (moves the robot a little)
    maneuvers.py run   <obj> <M>        teleport to the manoeuvre's start and drive it (needs bridge, controller STOPPED)
    <obj> = sofa | box | chair        M = 1..8

Interfaces (all on the shadow-bridge-multi-dds, ports from its etc/config.toml):
    Webots2Robocomp  :10006  getObjectPose / setObjectPose(DEF, pose in mm + quaternion): ground truth of 'shadow', TELEPORT of 'shadow',
                             and REMOVE/RESTORE of the object (move it 60 m outside the apartment; there is no deleteNode)
    OmniRobot        :10004  setSpeedBase(advx, advz, rot) in mm/s, mm/s, rad/s;  stopBase().  The base is DIFFERENTIAL: advx is ignored.
    DoorControl      :10017  tools/door.py open|close DOOR_0 (manoeuvre 7/8 leave through DOOR_0)
Closed loop on the supervisor's ground-truth pose, no agent in the loop, so the tape differs between runs only by the sensors' noise.

Frames: world.  node yaw th (the .wbt rotation about z); Shadow's forward is its local +y, so the heading in the world is  phi = th + pi/2.
(from Shadow.proto: ZED on +y; ROBOT_GEOMETRY.md.  Not yet verified live: `check` does that.)
"""
import math, os, subprocess, sys, time, tomllib

WORLDS = '/home/pbustos/robocomp/components/webots-shadow/worlds/piso'
BRIDGE = '/home/pbustos/robocomp/components/webots-shadow/components/shadow-bridge-multi-dds'
HFOV = 1.9198                        # ZED horizontal field of view, Shadow.proto Camera 'zed-ranger'
V_FWD, W_ROT, RATE_HZ = 0.20, 0.50, 20.0     # m/s, rad/s (below the controller's 0.6 / 1.0), command rate
ROBOT_R = 0.33                       # footprint circumradius, ROBOT_GEOMETRY.md (0.325)
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi


def load_gt(obj):
    return tomllib.load(open(f'{WORLDS}/threerooms-piso-living-stageA-{obj}.gt.toml', 'rb'))


# ------------------------------------------------------------------------------------------------------------ planning
def plan(obj, m):
    """-> list of steps. ('tp', x, y, phi) teleport (heading phi);  ('turn', phi);  ('line', x, y);  ('wait', s);  ('door', DEF, 'open'|'close');
    ('remove',) / ('restore',) the object;  ('mark', text) a label in the run log (the tape's event channel)."""
    g = load_gt(obj)
    cx, cy = g['object']['centre']['x'], g['object']['centre']['y']
    fphi = g['object']['front']['world_yaw']            # world direction of the front-face normal (0 = +x for all three objects)
    fx, fy = math.cos(fphi), math.sin(fphi)
    lx, ly = g['object']['box']['size_x'], g['object']['box']['size_y']
    half_front = 0.5 * (lx if g['object']['front']['local_axis'][1] == 'x' else ly)
    face = (cx + fx * half_front, cy + fy * half_front)   # centre of the front face
    toward = wrap(fphi + math.pi)                         # heading that LOOKS at the object from the front
    at = lambda d, off=0.0: (face[0] + fx * d - fy * off, face[1] + fy * d + fx * off)   # d from the front face, off to its left
    half_ang = lambda d: math.atan2(0.5 * ly, d + half_front)   # angular half-width of the object at range d (from the centre)
    S = []
    if m == 1:                                            # stare, frontal, still, 60 s, at 2 m from the front face
        x, y = at(2.0); S += [('tp', x, y, toward), ('mark', 'M1 stare start'), ('wait', 60), ('mark', 'M1 stare end')]
    elif m == 2:                                          # approach 3 -> 1 m and retreat
        x, y = at(3.0); x1, y1 = at(1.0)
        S += [('tp', x, y, toward), ('mark', 'M2 start 3 m'), ('wait', 5), ('line', x1, y1), ('mark', 'M2 at 1 m'), ('wait', 5),
              ('line', x, y, 'reverse'), ('mark', 'M2 back at 3 m'), ('wait', 5)]
    elif m == 3:                                          # turn in place until the object leaves the image on each side, and back
        x, y = at(2.0); out = HFOV / 2 + half_ang(2.0) + math.radians(10)     # centre bearing at which the whole object is out, +10 deg
        S += [('tp', x, y, toward), ('wait', 3)]
        for sgn in (+1, -1):
            S += [('mark', f'M3 turn {"left" if sgn > 0 else "right"}'), ('turn', wrap(toward + sgn * out)), ('wait', 3),
                  ('turn', toward), ('mark', 'M3 faced'), ('wait', 3)]
    elif m == 4:                                          # drive past at 1 m (differential base: heading = direction of travel)
        # Straight pass abeam the front face at 1 m, once each way.  The object is seen from the image centre (far) to the edge (abeam):
        # HALF a sweep per pass.  A full-width slide needs a turn (M3) or the pivot orbit (M5): see the prep note, problem P2.
        a, b = at(1.0, -2.5), at(1.0, +2.5)
        for p, q, tag in ((a, b, 'left-to-right'), (b, a, 'right-to-left')):
            S += [('tp', p[0], p[1], math.atan2(q[1] - p[1], q[0] - p[0])), ('mark', f'M4 pass {tag}'), ('wait', 2), ('line', q[0], q[1]),
                  ('mark', 'M4 pass end'), ('wait', 2)]
    elif m == 5:                                          # circle at R around the object centre (R = 2.0 does not fit room_1 with margin)
        R = float(os.environ.get('STAGEA_R', '1.7')); N = 24
        S += [('mark', f'M5 orbit R={R} N={N}: pivot to face the object, dwell, pivot to the chord, drive, repeat')]
        for k in range(N + 1):
            ang = fphi + 2 * math.pi * k / N
            px, py = cx + R * math.cos(ang), cy + R * math.sin(ang)
            if k == 0: S += [('tp', px, py, wrap(ang + math.pi))]
            else: S += [('turn_to', px, py), ('line', px, py)]
            S += [('turn', wrap(ang + math.pi)), ('mark', f'M5 vantage {k}'), ('wait', 2)]
    elif m == 6:                                          # born from a cut view: object half in the image, then turn to face it
        x, y = at(2.0); cut = HFOV / 2                    # the object's centre ON the image edge = half of it in view
        S += [('tp', x, y, wrap(toward + cut)), ('mark', 'M6 start, object half in view'), ('wait', 10), ('turn', toward),
              ('mark', 'M6 faced'), ('wait', 10)]
    elif m in (7, 8):                                     # leave the room through DOOR_0 for 60 s and return (8: object removed meanwhile)
        x, y = at(2.0); dx, dy = -3.60, 7.23              # DOOR_0 centre (worlds/piso .wbt: translation -3.58277 7.22555), wall normal +y
        S += [('tp', x, y, toward), ('mark', 'M%d look' % m), ('wait', 10), ('door', 'DOOR_0', 'open'), ('line', dx, dy - 1.2),
              ('line', dx, dy + 1.5), ('mark', 'M%d out of room_1' % m)]
        if m == 8: S += [('remove',), ('mark', 'M8 object removed (unseen)')]
        S += [('wait', 60), ('line', dx, dy - 1.2), ('line', x, y), ('turn', toward), ('mark', 'M%d back, looking' % m), ('wait', 30)]
        if m == 8: S += [('restore',), ('mark', 'M8 object restored for the next run')]
        S += [('door', 'DOOR_0', 'close')]
    return S


def clearance(steps, obj):
    """Smallest distance from any 'line' leg to the room_1 outline (wbt_rooms of the living world), minus ROBOT_R. Files only."""
    sys.path.insert(0, '/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/scripts')
    os.environ['WBT_PATH'] = f'{WORLDS}/threerooms-piso-living-stageA-{obj}.wbt'
    import wbt_rooms
    from shapely.geometry import LineString, Point, Polygon
    ext = Polygon(wbt_rooms.rooms()[0]['room_1']['poly']).buffer(0).exterior
    pts, cur = [], None
    for s in steps:
        if s[0] == 'tp': cur = (s[1], s[2]); pts.append(cur)
        elif s[0] in ('line', 'turn_to') and cur: cur = (s[1], s[2]); pts.append(cur)
    if len(pts) < 2: return min((ext.distance(Point(p)) for p in pts), default=float('nan')) - ROBOT_R
    return min(ext.distance(LineString([pts[i], pts[i + 1]])) for i in range(len(pts) - 1)) - ROBOT_R


# ------------------------------------------------------------------------------------------------------------ driving
class Bot:
    def __init__(self, obj):
        import Ice
        G = f'{BRIDGE}/generated'
        Ice.loadSlice(f'-I{G} --all {G}/Webots2Robocomp.ice')
        Ice.loadSlice(f'-I{G} --all {G}/OmniRobot.ice')
        import RoboCompWebots2Robocomp as W, RoboCompOmniRobot as O
        self.W, self.ic = W, Ice.initialize([])
        self.web = W.Webots2RobocompPrx.checkedCast(self.ic.stringToProxy('webots2robocomp:tcp -h localhost -p 10006'))
        self.base = O.OmniRobotPrx.checkedCast(self.ic.stringToProxy('omnirobot:tcp -h localhost -p 10004'))
        if self.web is None or self.base is None: sys.exit('bridge not reachable (10006 / 10004)')
        g = load_gt(obj); self.defn = g['object']['def']
        self.home = (g['object']['pose']['x'], g['object']['pose']['y'], g['object']['pose']['yaw'])
        self.log = open(f'/tmp/stageA_{obj}_{int(time.time())}.csv', 'w'); self.log.write('wall_ms,event,x,y,heading\n')

    def pose(self):
        p = self.web.getObjectPose('shadow'); q = p.orientation
        th = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return p.position.x / 1000, p.position.y / 1000, wrap(th + math.pi / 2)         # heading phi = th + pi/2

    def mark(self, text):
        x, y, h = self.pose(); self.log.write(f'{int(time.time()*1000)},"{text}",{x:.4f},{y:.4f},{h:.4f}\n'); self.log.flush(); print(text)

    def teleport(self, x, y, phi):
        th = wrap(phi - math.pi / 2); self.base.stopBase()
        pose = self.W.ObjectPose(self.W.Vector3(x * 1000, y * 1000, 28.1 + 20.0),        # 2 cm up, as tp.py
                                 self.W.Quaternion(0.0, 0.0, math.sin(th / 2), math.cos(th / 2)))
        self.web.setObjectPose('shadow', pose); time.sleep(4.0)

    def send(self, v, w): self.base.setSpeedBase(0.0, v * 1000.0, w)

    def turn(self, phi, tol=math.radians(1.0)):
        while True:
            e = wrap(phi - self.pose()[2])
            if abs(e) < tol: break
            self.send(0.0, math.copysign(max(0.05, min(W_ROT, 1.5 * abs(e))), e)); time.sleep(1 / RATE_HZ)
        self.base.stopBase(); time.sleep(0.5)

    def line(self, x1, y1, reverse=False, tol=0.03):
        while True:
            x, y, h = self.pose(); d = math.hypot(x1 - x, y1 - y)
            if d < tol: break
            bearing = math.atan2(y1 - y, x1 - x) + (math.pi if reverse else 0.0)
            e = wrap(bearing - h)
            v = min(V_FWD, 0.5 * d + 0.03) * (-1 if reverse else 1) * max(0.0, math.cos(e))
            self.send(v, max(-W_ROT, min(W_ROT, 2.0 * e))); time.sleep(1 / RATE_HZ)
        self.base.stopBase(); time.sleep(0.5)

    def move_object(self, x, y, yaw):
        p = self.web.getObjectPose(self.defn); th = yaw
        self.web.setObjectPose(self.defn, self.W.ObjectPose(self.W.Vector3(x * 1000, y * 1000, p.position.z),
                               self.W.Quaternion(0.0, 0.0, math.sin(th / 2), math.cos(th / 2))))

    def run(self, steps):
        try:
            for s in steps:
                k = s[0]
                if k == 'tp': self.teleport(s[1], s[2], s[3])
                elif k == 'turn': self.turn(s[1])
                elif k == 'turn_to':
                    x, y, _ = self.pose(); self.turn(math.atan2(s[2] - y, s[1] - x))
                elif k == 'line': self.line(s[1], s[2], reverse=len(s) > 3)
                elif k == 'wait': self.base.stopBase(); time.sleep(s[1])
                elif k == 'mark': self.mark(s[1])
                elif k == 'door':
                    subprocess.run(['python3', 'tools/door.py', s[2], s[1]], cwd=BRIDGE, check=False); time.sleep(3)
                elif k == 'remove': self.move_object(60.0, 60.0, self.home[2]); self.mark('removed')
                elif k == 'restore': self.move_object(self.home[0], self.home[1], self.home[2]); self.mark('restored')
        finally:
            self.base.stopBase()


def main(a):
    if a[0] == 'plan':
        for m in ([int(a[2])] if len(a) > 2 else range(1, 9)):
            S = plan(a[1], m); print(f'--- M{m}  clearance of the legs to the walls (m, after the robot radius): {clearance(S, a[1]):+.2f}')
            for s in S: print('   ', s)
    elif a[0] == 'check':
        bot = Bot('box'); x0, y0, h0 = bot.pose(); t = time.time()
        while time.time() - t < 1.5: bot.send(0.2, 0.0); time.sleep(1 / RATE_HZ)
        bot.base.stopBase(); time.sleep(0.5); x1, y1, h1 = bot.pose()
        print(f'moved {math.hypot(x1-x0, y1-y0):.3f} m along {math.degrees(math.atan2(y1-y0, x1-x0)):.1f} deg; heading phi={math.degrees(h0):.1f} deg '
              f'=> {"OK, phi = node yaw + 90 deg" if abs(wrap(math.atan2(y1-y0, x1-x0) - h0)) < 0.2 else "MISMATCH: fix the +pi/2"}')
    elif a[0] == 'run':
        Bot(a[1]).run(plan(a[1], int(a[2])))
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:] or ['-h'])
