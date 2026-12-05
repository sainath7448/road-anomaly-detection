"""Unit tests for the rule engine on SYNTHETIC track data (no models, no real video needed).
Every rule has a positive case (it must fire) and at least one negative case (it must not).
Run:  python -m pytest -q tests          (needs numpy, opencv-python-headless, pytest)
"""
import os, sys
import cv2, numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from road_anomaly import events as E

FPS, W, H = 24.0, 1280, 720


def data_from(frames, heads=None):
    n = len(frames)
    return dict(fps=FPS, W=W, H=H, veh=frames, head=heads or [[] for _ in range(n)], acc=[[] for _ in range(n)])


def box(x, y, w, h): return [float(x), float(y), float(x + w), float(y + h)]


def moving(tid, cls, n, x0, y0, vx, w=80, h=50, vy=0.0):
    return {f: (tid, cls, 0.9, box(x0 + vx * f, y0 + vy * f, w, h)) for f in range(n)}


def frames_of(*objs, n):
    return [[o[f] for o in objs if f in o] for f in range(n)]


def tracks_of(frames): return E.build_tracks(frames)


# ----------------------------------------------------------------------------- wrong-way
def test_wrong_way_fires_on_vehicle_against_flow():
    n = 60
    flow = [moving(i, "car", n, 100 + 25 * i, 300, 8) for i in range(1, 6)]
    rogue = moving(9, "car", n, 900, 300, -8)
    tr, tc = tracks_of(frames_of(*flow, rogue, n=n))
    ev = E.wrong_way(tr, tc, FPS, W)
    assert [e["tracks"] for e in ev] == [[9]] and ev[0]["type"] == "wrong_way"


def test_wrong_way_quiet_when_all_same_direction():
    n = 60
    flow = [moving(i, "car", n, 100 + 25 * i, 300, 8) for i in range(1, 7)]
    tr, tc = tracks_of(frames_of(*flow, n=n))
    assert E.wrong_way(tr, tc, FPS, W) == []


def test_wrong_way_quiet_for_opposite_carriageway():
    """Oncoming traffic on the other carriageway (different image cells) is normal, not wrong-way."""
    n = 60
    near = [moving(i, "car", n, 100 + 25 * i, 300, 8) for i in range(1, 6)]
    far = [moving(10 + i, "car", n, 900 - 25 * i, 600, -8) for i in range(1, 6)]
    tr, tc = tracks_of(frames_of(*near, *far, n=n))
    assert E.wrong_way(tr, tc, FPS, W) == []


# ----------------------------------------------------------------------------- triple riding
def _moto_with_riders(k, n=12):
    out = []
    for f in range(n):
        d = [(1, "motorcycle", 0.9, box(100, 200, 80, 100))]
        for i in range(k): d.append((10 + i, "person", 0.9, box(100 + 18 * i, 120, 30, 130)))
        out.append(d)
    return out


def test_triple_riding_fires_with_three_persons():
    fr = _moto_with_riders(3); d = data_from(fr)
    ev = E.triple_riding(d, tracks_of(fr)[0], FPS)
    assert len(ev) == 1 and ev[0]["type"] == "triple_riding" and ev[0]["tracks"] == [1]


def test_triple_riding_quiet_with_two_persons():
    fr = _moto_with_riders(2)
    assert E.triple_riding(data_from(fr), tracks_of(fr)[0], FPS) == []


def test_triple_riding_needs_persistence():
    fr = _moto_with_riders(3, n=4)          # only 4 frames (< 6 required)
    assert E.triple_riding(data_from(fr), tracks_of(fr)[0], FPS) == []


# ----------------------------------------------------------------------------- collision
def _two_bikes(stop):
    n = 60; a, b = {}, {}
    for f in range(n):
        ax = min(10 * f, 280) if stop else 10 * f
        bx = max(600 - 10 * f, 340) if stop else 600 - 10 * f
        a[f] = (1, "motorcycle", 0.9, box(ax, 300, 90, 90)); b[f] = (2, "motorcycle", 0.9, box(bx, 300, 90, 90))
    return frames_of(a, b, n=n)


def test_collision_fires_when_bikes_touch_and_stop():
    tr, tc = tracks_of(_two_bikes(stop=True)); ev = E.collisions(tr, tc, FPS)
    assert len(ev) == 1 and ev[0]["type"] == "collision" and set(ev[0]["tracks"]) == {1, 2}
    assert "speed drop" in ev[0]["reason"]


def test_collision_quiet_when_bikes_pass_each_other():
    tr, tc = tracks_of(_two_bikes(stop=False))
    assert E.collisions(tr, tc, FPS) == []


def test_collision_quiet_when_boxes_never_touch():
    n = 60; a = {f: (1, "car", .9, box(10 * f, 300, 90, 90)) for f in range(n)}; b = {f: (2, "car", .9, box(600 - 10 * f, 500, 90, 90)) for f in range(n)}
    tr, tc = tracks_of(frames_of(a, b, n=n))
    assert E.collisions(tr, tc, FPS) == []


# ----------------------------------------------------------------------------- rider fall
def _person_fall(lying, bike):
    n = 30; p = {}
    for f in range(n):
        b = box(200, 300, 40, 80) if (f < 12 or not lying) else box(200, 345, 90, 40)
        p[f] = (7, "person", .9, b)
    objs = [p]
    if bike: objs.append({f: (3, "motorcycle", .9, box(190, 330, 90, 60)) for f in range(n)})
    fr = frames_of(*objs, n=n); return data_from(fr), fr


def test_rider_fall_fires_next_to_motorcycle():
    d, fr = _person_fall(True, True); tr, tc = tracks_of(fr)
    ev = E.rider_fall(d, tr, tc, FPS)
    assert len(ev) == 1 and ev[0]["type"] == "rider_fall" and 3 in ev[0]["tracks"]


def test_rider_fall_quiet_if_person_stays_upright():
    d, fr = _person_fall(False, True); tr, tc = tracks_of(fr)
    assert E.rider_fall(d, tr, tc, FPS) == []


def test_rider_fall_quiet_without_motorcycle_nearby():
    d, fr = _person_fall(True, False); tr, tc = tracks_of(fr)
    assert E.rider_fall(d, tr, tc, FPS) == []


# ----------------------------------------------------------------------------- abrupt stop
def _car(speeds):
    x = 100.0; tr = {}
    for f, v in enumerate(speeds): x += v; tr[f] = (1, "car", .9, box(x, 300, 80, 50))
    return frames_of(tr, n=len(speeds))


def test_abrupt_stop_fires():
    fr = _car([12] * 30 + [0] * 30); tr, tc = tracks_of(fr)
    ev = E.abrupt_stop(tr, tc, FPS, W, H)
    assert len(ev) == 1 and ev[0]["type"] == "abrupt_stop"


def test_abrupt_stop_quiet_at_constant_speed():
    fr = _car([12] * 60); tr, tc = tracks_of(fr)
    assert E.abrupt_stop(tr, tc, FPS, W, H) == []


def test_abrupt_stop_quiet_for_gradual_braking():
    fr = _car([12 - 0.2 * f for f in range(60)]); tr, tc = tracks_of(fr)
    assert E.abrupt_stop(tr, tc, FPS, W, H) == []


# ----------------------------------------------------------------------------- dropped object (open set)
VW, VH, NF, APPEAR = 640, 360, 144, 72


def _video(path):
    rng = np.random.RandomState(0)
    bg = (np.full((VH, VW, 3), 110, np.uint8) + rng.randint(0, 12, (VH, VW, 3), dtype=np.uint8))
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (VW, VH))
    for f in range(NF):
        im = bg.copy()
        if f >= APPEAR: cv2.rectangle(im, (400, 250), (430, 280), (30, 90, 220), -1)      # saturated orange-ish object appears
        vw.write(im)
    vw.release()


def _debris_data(truck, ghost):
    fr = [[] for _ in range(NF)]
    # truck box in the 640x360 video's coordinates, to the left of the object
    for f in range(NF):
        fr[f] = [(1, "truck", .9, [200.0, 200.0, 330.0, 300.0])] if truck else []
        if ghost and f <= APPEAR - 2: fr[f].append((5, "person", .9, [395.0, 245.0, 440.0, 285.0]))
    d = data_from(fr); d["W"], d["H"] = VW, VH; return d


@pytest.fixture(scope="module")
def vid(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "synthetic.mp4"; _video(p); return str(p)


def test_dropped_object_fires_next_to_large_vehicle(vid):
    ev = E.debris(vid, _debris_data(truck=True, ghost=False), FPS, VW, VH)
    assert len(ev) == 1 and ev[0]["type"] == "debris"
    x1, y1, x2, y2 = ev[0]["box"]; assert 380 <= x1 <= 440 and 230 <= y1 <= 290


def test_dropped_object_quiet_without_large_vehicle_nearby(vid):
    assert E.debris(vid, _debris_data(truck=False, ghost=False), FPS, VW, VH) == []


def test_dropped_object_quiet_where_a_tracked_person_just_stood(vid):
    """A blob in the spot a tracked person occupied seconds earlier is a left-behind ghost, not a new object."""
    assert E.debris(vid, _debris_data(truck=True, ghost=True), FPS, VW, VH) == []


def test_dropped_object_quiet_on_empty_static_road(tmp_path):
    p = tmp_path / "empty.mp4"; rng = np.random.RandomState(0)
    bg = np.full((VH, VW, 3), 110, np.uint8) + rng.randint(0, 12, (VH, VW, 3), dtype=np.uint8)
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 24, (VW, VH))
    for _ in range(NF): vw.write(bg)
    vw.release()
    assert E.debris(str(p), _debris_data(truck=True, ghost=False), FPS, VW, VH) == []


# ----------------------------------------------------------------------------- helmet voting / rider counting gates
def _rider_data(n, head_w=26, head_cls="not_helmet", conf=0.8, car=False, person=True):
    veh, heads = [], []
    for f in range(n):
        v = [(1, "motorcycle", .9, box(100, 300, 80, 100))]
        if person: v.append((2, "person", .9, box(110, 225, 60, 130)))
        if car: v.append((3, "car", .9, box(90, 250, 140, 220)))       # nearer (lower bottom edge) and covers the rider
        veh.append(v); heads.append([(50, head_cls, conf, box(125, 230, head_w, head_w))])
    return data_from(veh, heads)


def test_bare_head_on_motorcycle_is_counted_as_no_helmet():
    rej = []; fin, *_ = E.helmet_tracks(_rider_data(20), rejected=rej)
    assert fin == {50: "not_helmet"} and rej == []


def test_tiny_bare_head_is_not_counted_but_reported():
    rej = []; fin, *_ = E.helmet_tracks(_rider_data(20, head_w=12), rejected=rej)
    assert fin == {} and "wide" in rej[0]["reason"]


def test_bare_head_behind_a_nearer_car_is_not_counted():
    rej = []; fin, *_ = E.helmet_tracks(_rider_data(20, car=True), rejected=rej)
    assert fin == {} and "hidden" in rej[0]["reason"]


def test_short_track_is_not_counted():
    fin, *_ = E.helmet_tracks(_rider_data(E.MIN_HITS - 1)); assert fin == {}


def test_head_without_person_box_is_not_counted():
    rej = []; fin, *_ = E.helmet_tracks(_rider_data(20, head_cls="helmet", person=False), rejected=rej)
    assert fin == {} and "person box" in rej[0]["reason"]


def test_vote_is_confidence_weighted_not_frame_count():
    d = _rider_data(16)
    for f in range(16):       # 6 confident 'helmet' frames vs 10 weak 'head' frames
        d["head"][f] = [(50, "helmet", .9, box(125, 230, 26, 26))] if f < 6 else [(50, "not_helmet", .3, box(125, 230, 26, 26))]
    fin, *_ = E.helmet_tracks(d); assert fin == {50: "helmet"}       # 5.4 > 3.0


def test_head_off_any_motorcycle_is_ignored():
    d = _rider_data(20); d["veh"] = [[x for x in v if x[1] != "motorcycle"] for v in d["veh"]]
    fin, *_ = E.helmet_tracks(d); assert fin == {}
