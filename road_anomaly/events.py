"""Stage 2 - rule/heuristic event engine on top of cached learned detections.

Learned: helmet / head classification, vehicle + person detection/tracking, accident model (advisory).
Heuristic (explainable rules on tracks): wrong-way, triple riding, collision, rider fall, abrupt stop,
static debris / dropped cargo (open-set background-change detector).
Every event carries a human-readable `reason` and a 0..1 heuristic `confidence`.
"""
import collections, math
import numpy as np
import cv2

VEH = {"car", "motorcycle", "bus", "truck"}
ACCIDENT_TYPES = {"collision", "rider_fall"}
ANOMALY_TYPES = {"abrupt_stop", "debris"}


def tstr(f, fps):
    t = f / fps
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def build_tracks(frames):
    tr = collections.defaultdict(dict); cls = collections.defaultdict(collections.Counter)
    for f, dets in enumerate(frames):
        for tid, c, s, box in dets:
            tr[tid][f] = box; cls[tid][c] += 1
    return tr, {t: c.most_common(1)[0][0] for t, c in cls.items()}


def ctr(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
def scale(b): return math.sqrt(max(1.0, (b[2] - b[0]) * (b[3] - b[1])))


def speed_series(track, fps, k=6):
    """speed in body-sizes / second between frames f-k and f (None if not available)."""
    fs = sorted(track); sp = {}
    for f in fs:
        g = f - k
        if g in track:
            (x0, y0), (x1, y1) = ctr(track[g]), ctr(track[f])
            ds = scale(track[f]) - scale(track[g])           # approaching / receding also counts as motion
            sp[f] = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + ds ** 2) / k * fps / scale(track[f])
    return sp


# ---------------------------------------------------------------- helmet / riders
def rider_ok(h, motos):
    cx, cy = ctr(h); bw = h[2] - h[0]
    for m in motos:
        w, hh = m[2] - m[0], m[3] - m[1]
        if m[0] - 0.35 * w <= cx <= m[2] + 0.35 * w and m[1] - 1.6 * hh - 2 * bw <= cy <= m[1] + 0.55 * hh:
            return True
    return False


def _inside(b, cx, cy): return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def _inter(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def head_support(boxes, veh_frames):
    """Evidence that a tracked head really belongs to a rider: fraction of frames where it sits inside a detected person box,
    where that person box touches a motorcycle box, and where that person is hidden (>=40%) by a nearer car/bus/truck
    (nearer = its bottom edge is lower in the image). Also the median head width in pixels."""
    n = pers = moto = occl = 0
    for f, (_, _, b) in boxes.items():
        cx, cy = ctr(b); n += 1; dets = veh_frames[f]
        ps = [d[3] for d in dets if d[1] == "person" and _inside(d[3], cx, cy)]
        if not ps: continue
        p = min(ps, key=lambda q: (q[2] - q[0]) * (q[3] - q[1])); pa = max(1.0, (p[2] - p[0]) * (p[3] - p[1])); pers += 1
        if any(d[1] == "motorcycle" and _inter(p, d[3]) > 0 for d in dets): moto += 1
        if any(d[1] in ("car", "bus", "truck") and d[3][3] > p[3] + 2 and _inter(p, d[3]) / pa >= 0.4 for d in dets): occl += 1
    n = max(1, n)
    return dict(person=pers / n, moto=moto / n, occluded=occl / n, width=float(np.median([b[2][2] - b[2][0] for b in boxes.values()])))


# gates for counting a rider (see README "Rider counting rules")
MIN_HITS = 8            # frames a head track must be seen on a motorcycle before it is counted at all
MIN_PERSON = 0.5        # fraction of frames where the head sits inside a detected person box
NOHELMET_MIN_WIDTH = 20  # px at the processed resolution: a bare-head claim needs a head big enough to judge
NOHELMET_MIN_MOTO = 0.9  # ... a person box touching a motorcycle in >=90% of frames
NOHELMET_MAX_OCCL = 0.2  # ... and not hidden by a nearer vehicle in more than 20% of frames


def helmet_tracks(data, min_hits=MIN_HITS, rejected=None):
    """Per head-track confidence-weighted vote (helmet vs head). A rider is only counted if the track is long enough and
    is supported by a person box. A 'no helmet' verdict, which flags a violation, additionally needs a large enough,
    unoccluded head on a motorcycle; otherwise it is NOT counted and is listed in `rejected` as unconfirmed."""
    votes = collections.defaultdict(lambda: collections.defaultdict(float)); hits = collections.Counter()
    first = {}; boxes = collections.defaultdict(dict)
    for f, (heads, veh) in enumerate(zip(data["head"], data["veh"])):
        motos = [b for _, c, _, b in veh if c == "motorcycle"]
        for tid, cl, s, b in heads:
            if not rider_ok(b, motos): continue
            votes[tid][cl] += s; hits[tid] += 1; first.setdefault(tid, f); boxes[tid][f] = (cl, s, b)
    final = {}
    for t, v in votes.items():
        if hits[t] < min_hits: continue
        sup = head_support(boxes[t], data["veh"]); cl = max(v, key=v.get); why = None
        if sup["person"] < MIN_PERSON: why = f"head not inside a person box ({sup['person']:.0%} of frames)"
        elif cl == "not_helmet":
            if sup["width"] < NOHELMET_MIN_WIDTH: why = f"head only {sup['width']:.0f}px wide"
            elif sup["moto"] < NOHELMET_MIN_MOTO: why = f"person touches a motorcycle in only {sup['moto']:.0%} of frames"
            elif sup["occluded"] > NOHELMET_MAX_OCCL: why = f"rider hidden by a nearer vehicle in {sup['occluded']:.0%} of frames"
        if why:
            if rejected is not None: rejected.append(dict(track=t, verdict=cl, first_frame=first[t], hits=hits[t], reason=why))
            continue
        final[t] = cl
    return final, first, boxes, hits


# ---------------------------------------------------------------- rules
def wrong_way(tracks, tcls, fps, W, min_scale=22, cell=48):
    """Compare each vehicle's direction with the local traffic-flow field built from every OTHER track that passes
    through the same image cells (so opposite carriageways are not mixed up)."""
    info = {}
    for t, tr in tracks.items():
        if tcls[t] not in VEH or len(tr) < 12: continue
        fs = sorted(tr); n = max(3, len(fs) // 5)
        a = np.mean([ctr(tr[f]) for f in fs[:n]], 0); b = np.mean([ctr(tr[f]) for f in fs[-n:]], 0)
        v = b - a; d = np.linalg.norm(v); sc = np.mean([scale(tr[f]) for f in fs])
        if sc < min_scale or d < max(35, 0.6 * sc): continue          # tiny / not clearly moving
        cells = set()
        for f in fs:
            cx, cy = ctr(tr[f])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1): cells.add((int(cx // cell) + dx, int(cy // cell) + dy))
        info[t] = dict(v=v / d, f=fs[len(fs) // 2], cells=cells)
    ev = []
    for t, i in info.items():
        others = [u for u, j in info.items() if u != t and len(i["cells"] & j["cells"]) >= 2]
        if len(others) < 3: continue
        opp = sum(1 for u in others if float(np.dot(i["v"], info[u]["v"])) < -0.3)
        frac = opp / len(others)
        if frac >= 0.8:
            ev.append(dict(type="wrong_way", frame=i["f"], tracks=[t], confidence=round(min(1, frac * min(1, len(others) / 5)), 2),
                           reason=f"Wrong way: {tcls[t]} #{t} moving against {int(frac*100)}% of {len(others)} vehicles in the same lane area"))
    return ev


def triple_riding(data, tracks_p, fps):
    cnt = collections.defaultdict(list)   # moto tid -> [(frame, n_persons, boxes)]
    for f, dets in enumerate(data["veh"]):
        motos = [(t, b) for t, c, _, b in dets if c == "motorcycle"]
        persons = [b for _, c, _, b in dets if c == "person"]
        persons = [p for k, p in enumerate(persons) if all(iou(p, q) < 0.6 for q in persons[:k])]
        per = collections.defaultdict(int)
        for p in persons:
            pa = (p[2] - p[0]) * (p[3] - p[1]); best = None
            for t, m in motos:
                ix = max(0, min(p[2], m[2]) - max(p[0], m[0])); iy = max(0, min(p[3], m[3]) - max(p[1], m[1]))
                fr = ix * iy / pa
                if fr >= 0.25 and ctr(p)[1] < ctr(m)[1] + 0.2 * (m[3] - m[1]) and (best is None or fr > best[0]): best = (fr, t)
            if best: per[best[1]] += 1
        for t, n in per.items(): cnt[t].append((f, n))
    ev = []
    for t, l in cnt.items():
        hot = [f for f, n in l if n >= 3]
        if len(hot) >= 6:
            ev.append(dict(type="triple_riding", frame=hot[0], tracks=[t], confidence=round(min(1, len(hot) / 12), 2), span=(hot[0], hot[-1]),
                           reason=f"Triple riding: 3+ persons on motorcycle #{t} in {len(hot)} frames"))
    return ev


def smooth_track(tr, k=5):
    fs = sorted(tr); out = {}
    for i, f in enumerate(fs):
        w = [tr[g] for g in fs[max(0, i - k // 2): i + k // 2 + 1]]
        out[f] = [float(np.median([b[j] for b in w])) for j in range(4)]
    return out


def collisions(tracks, tcls, fps):
    """Two tracked vehicles whose boxes touch, were moving before contact, stay entangled afterwards and
    lose >=70% of their speed (a pass-by/occlusion keeps its speed and separates again)."""
    tracks = {t: smooth_track(tr) for t, tr in tracks.items() if tcls[t] in VEH and len(tr) >= 20 and np.mean([scale(b) for b in tr.values()]) >= 70}
    sp = {t: speed_series(tr, fps) for t, tr in tracks.items()}
    ids = list(sp); ev = []
    for a_i, a in enumerate(ids):
        for b in ids[a_i + 1:]:
            common = sorted(set(tracks[a]) & set(tracks[b]))
            for f in common:
                I = iou(tracks[a][f], tracks[b][f])
                if I < 0.05 or min(f - min(tracks[a]), f - min(tracks[b])) < 20: continue
                if f - 10 in tracks[a] and f - 10 in tracks[b] and iou(tracks[a][f - 10], tracks[b][f - 10]) >= 0.03: continue   # contact must be new
                after = [iou(tracks[a][g], tracks[b][g]) for g in range(f + 1, f + 16) if g in tracks[a] and g in tracks[b]]
                if len(after) < 10 or np.mean([x >= 0.03 for x in after]) < 0.8: continue       # must stay entangled
                da0 = math.dist(ctr(tracks[a][f - 10]), ctr(tracks[b][f - 10])) if f - 10 in tracks[a] and f - 10 in tracks[b] else None
                if da0 is None or da0 < 1.15 * math.dist(ctr(tracks[a][f]), ctr(tracks[b][f])): continue   # must be closing in
                best = None
                for t in (a, b):
                    pre = [sp[t][g] for g in range(f - 14, f + 1) if g in sp[t]]
                    post = [sp[t][g] for g in range(f + 6, f + 20) if g in sp[t]]
                    if len(pre) < 10 or len(post) < 8: continue
                    p0 = float(np.percentile(pre, 75)); p1 = float(np.median(post))
                    if p0 >= 0.45 and p1 <= 0.3 * p0 and p1 <= 0.3:
                        drop = 1 - p1 / p0
                        if best is None or drop > best[0]: best = (drop, t)
                if best:
                    drop = best[0]
                    ev.append(dict(type="collision", frame=f, tracks=[a, b], confidence=round(min(1, 0.5 * min(1, I / 0.3) + 0.5 * drop), 2),
                                   reason=f"Collision: {tcls[a]} #{a} x {tcls[b]} #{b}, box IoU {I:.2f} + speed drop {int(drop*100)}% (#{best[1]})"))
                    break
    return ev


def rider_fall(data, tracks, tcls, fps):
    """person that was upright near a motorcycle and is then lying (box wider than tall) for a sustained time."""
    ev = []
    for t, tr in tracks.items():
        if tcls[t] != "person" or len(tr) < 10: continue
        fs = sorted(tr); asp = {f: (tr[f][2] - tr[f][0]) / max(1, tr[f][3] - tr[f][1]) for f in fs}
        up = [f for f in fs if asp[f] < 0.85]; ly = [f for f in fs if asp[f] > 1.1]
        if len(up) < 3 or len(ly) < 4: continue
        fl = ly[0]
        if not any(f < fl for f in up): continue
        # near a motorcycle/vehicle at some point
        near = None
        for f in range(max(0, fl - 5), fl + 10):
            for m, c, _, b in (data["veh"][f] if f < len(data["veh"]) else []):
                if c in ("motorcycle", "bicycle") and iou(tr.get(f, tr[fl]), b) > 0 or (c in ("motorcycle", "bicycle") and math.dist(ctr(tr[fl]), ctr(b)) < 1.5 * scale(b)):
                    near = (m, c); break
            if near: break
        if not near: continue
        a0 = float(np.median([asp[f] for f in up])); a1 = float(np.median([asp[f] for f in ly]))
        ev.append(dict(type="rider_fall", frame=fl, tracks=[t, near[0]], confidence=round(min(1, 0.5 + 0.5 * min(1, (a1 - a0) / 1.0)), 2),
                       reason=f"Rider down: person #{t} box aspect {a0:.2f}->{a1:.2f} (upright->lying) next to {near[1]} #{near[0]}"))
    return ev


def abrupt_stop(tracks, tcls, fps, W, H):
    ev = []
    for t, tr in tracks.items():
        if tcls[t] not in VEH or len(tr) < 24 or np.mean([scale(b) for b in tr.values()]) < 25: continue
        sp = speed_series(tr, fps, k=8); fs = sorted(sp)
        for i in range(8, len(fs) - 10):
            pre = [sp[g] for g in fs[i - 8:i]]; post = [sp[g] for g in fs[i:i + 10]]
            if fs[i + 9] - fs[i] != 9: continue
            p0, p1 = float(np.median(pre)), float(np.median(post))
            if p0 >= 2.5 and p1 <= 0.15 * p0 and p1 < 0.4:
                x, y = ctr(tr[fs[i]]); b = tr[fs[i]]
                if b[0] < 8 or b[2] > W - 8 or b[3] > H - 8: break
                ev.append(dict(type="abrupt_stop", frame=fs[i], tracks=[t], confidence=round(min(1, 1 - p1 / p0), 2),
                               reason=f"Abrupt stop: {tcls[t]} #{t} speed {p0:.1f}->{p1:.1f} body-sizes/s in {10/fps:.1f}s"))
                break
    return ev


GHOST_FRAC, GHOST_SECONDS = 0.45, 4.0


def left_behind(data, box, f0, fps):
    """True if >=45% of the blob lay inside a tracked vehicle/person box during the 4 s before it was first seen.
    Such a blob is where something already tracked was (a bike that fell or moved away, its shadow or the exposed road),
    not an object that appeared from nothing."""
    area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    for g in range(max(0, int(f0 - GHOST_SECONDS * fps)), min(f0 + 1, len(data["veh"]))):
        for _, c, _, vb in data["veh"][g]:
            if _inter(box, vb) / area >= GHOST_FRAC: return True
    return False


def debris(video, data, fps, W, H, step=4):
    """Open-set static-object detector: pixels that differ from the early background, are outside every detected
    vehicle/person box and stay unchanged for >=1 s => dropped cargo / obstruction."""
    cap = cv2.VideoCapture(video); sw, sh = 320, int(320 * H / W); fr = []
    i = 0
    while True:
        ok, im = cap.read()
        if not ok: break
        if i % step == 0:
            fr.append((i, cv2.GaussianBlur(cv2.cvtColor(cv2.resize(im, (sw, sh)), cv2.COLOR_BGR2LAB), (5, 5), 0).astype(np.float32)))
        i += 1
    if len(fr) < 12: return []
    def mask_at(f):
        m = np.zeros((sh, sw), np.uint8)
        for _, c, _, b in data["veh"][min(f, len(data["veh"]) - 1)]:
            x1, y1, x2, y2 = [int(v * sw / W) for v in b]; pad = 6
            cv2.rectangle(m, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), 1, -1)
        return m
    K = 12                                             # 2 s warm-up before anything may be flagged
    wlen = int(0.75 * fps) // step + 1; ev = []; seen = []
    for j in range(K + wlen, len(fr)):
        win = fr[j - wlen + 1: j + 1]
        past = np.stack([g for _, g in fr[max(0, j - wlen + 1 - 40): j - wlen + 1]])
        bg = np.median(past, 0)                          # causal Lab background (road before the candidate appeared)
        ds = []; abd = []
        for f, g in win:
            g2 = g.copy(); g2[..., 0] -= (np.median(g[..., 0]) - np.median(bg[..., 0]))   # exposure compensation (L)
            ds.append((np.sqrt(((g2 - bg) ** 2).sum(-1)) > 28) & (mask_at(f) == 0)); abd.append(np.sqrt(((g2 - bg)[..., 1:] ** 2).sum(-1)))
        stable = np.mean(ds, 0) >= 0.85; chroma = np.mean(abd, 0)
        tdiff = np.sqrt(((win[-1][1] - win[0][1]) ** 2).sum(-1))
        cand = (stable & (tdiff < 14)).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        cand = cv2.dilate(cand, np.ones((5, 5), np.uint8))   # merge scattered fragments (e.g. several dropped boxes) into one object cluster
        n, lab, st, cen = cv2.connectedComponentsWithStats(cand)
        for k in range(1, n):
            x, y, w, h, a = st[k]
            if not (0.0015 * sw * sh <= a <= 0.03 * sw * sh): continue
            if float(tdiff[lab == k].mean()) > 10: continue
            cm = float(chroma[lab == k].mean())
            if cm < 5.0: continue                               # shadows / exposure drift change brightness but not colour
            if y < 0.3 * sh: continue                           # sky / far background is unreliable
            box = [x * W / sw, y * H / sh, (x + w) * W / sw, (y + h) * H / sh]
            if any(iou(box, s) > 0.1 or math.dist(ctr(box), ctr(s)) < 60 for s in seen): continue
            near = None
            for g in range(max(0, win[0][0] - int(3 * fps)), win[0][0] + 1):
                for tid, c, _, vb in data["veh"][min(g, len(data["veh"]) - 1)]:
                    if c in VEH and scale(vb) >= 60 and math.dist(ctr(box), ctr(vb)) < 3.0 * scale(vb): near = (tid, c)
            if near is None: continue                           # open-set rule: object must have been dropped next to a large vehicle
            if left_behind(data, box, win[0][0], fps): seen.append(box); continue  # ghost: that spot was occupied by a tracked vehicle/person just before
            seen.append(box)
            ev.append(dict(type="debris", frame=win[0][0], tracks=[], box=box, confidence=round(min(1, a / (0.004 * sw * sh)) * 0.6, 2),
                           reason=f"Dropped object: {int(a)}px static blob appeared beside {near[1]} #{near[0]} and stayed unchanged >=0.75s (not a tracked vehicle)"))
    return ev


def accident_model_support(data, f, fps, win=1.5):
    best = None
    for g in range(max(0, int(f - win * fps)), min(len(data["acc"]), int(f + win * fps))):
        for c, s, b in data["acc"][g]:
            if c == "detected-injury" and s >= 0.5 and (best is None or s > best[0]): best = (s, g)
    return best


def analyse(video, data):
    fps, W, H = data["fps"], data["W"], data["H"]
    tracks, tcls = build_tracks(data["veh"])
    ev = []
    rejected = []
    fin, first, hboxes, hits = helmet_tracks(data, rejected=rejected)
    for t, cl in fin.items():
        if cl == "not_helmet":
            s = np.mean([x[1] for x in hboxes[t].values()])
            ev.append(dict(type="no_helmet", frame=first[t], tracks=[t], confidence=round(float(s), 2),
                           reason=f"No helmet: bare head detected on rider for {hits[t]} frames (avg conf {s:.2f})"))
    ev += wrong_way(tracks, tcls, fps, W) + triple_riding(data, tracks, fps) + collisions(tracks, tcls, fps)
    ev += rider_fall(data, tracks, tcls, fps) + abrupt_stop(tracks, tcls, fps, W, H) + debris(video, data, fps, W, H)
    for e in ev:
        if e["type"] in ACCIDENT_TYPES:
            s = accident_model_support(data, e["frame"], fps)
            if s: e["reason"] += f"; accident model corroborates (detected-injury {s[0]:.2f})"; e["learned_support"] = round(s[0], 2)
    ev.sort(key=lambda e: e["frame"])
    for e in ev: e["time"] = tstr(e["frame"], fps); e["time_s"] = round(e["frame"] / fps, 2)
    return ev, dict(helmet_final=fin, helmet_first=first, helmet_boxes=hboxes, tracks=tracks, tcls=tcls, helmet_rejected=rejected)
