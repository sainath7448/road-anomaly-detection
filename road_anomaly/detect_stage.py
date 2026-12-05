"""Stage 1 - learned detectors + tracking. Results are cached so rules/rendering can be re-run in seconds.

 * COCO YOLOv8m (ultralytics, ByteTrack): person / bicycle / car / motorcycle / bus / truck  [learned]
 * Helmet YOLOv8 (JarvanLee/yolov8-helmet-violation-detection): helmet / head(=no helmet) + ByteTrack [learned]
 * Accident YOLOv8x (Enos-123/accident-evaluator-yolov8x): injury/severity/fire/smoke, every Nth frame [learned, advisory]
"""
import os, pickle
import cv2
from ultralytics import YOLO

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = lambda *p: os.path.join(HERE, "models", *p)
TRACKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bytetrack.yaml")
COCO_IDS = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def _interp(frames, stride):
    """Fill the frames the models skipped by linearly interpolating each track id's box between processed frames."""
    n = len(frames); last = ((n - 1) // stride) * stride
    for a in range(0, last + 1, stride):
        b = a + stride
        if b > n - 1: b = a if a == n - 1 else None
        for f in range(a + 1, min(a + stride, n)):
            if b is None or b == a:                        # tail after the last processed frame: hold
                frames[f] = list(frames[a]); continue
            nb = {d[0]: d for d in frames[b]}; w = (f - a) / (b - a); out = []
            for tid, c, s, bx in frames[a]:
                if tid in nb: out.append((tid, c, s, [x0 + (x1 - x0) * w for x0, x1 in zip(bx, nb[tid][3])]))
            frames[f] = out
    return frames


def run(video, cache, imgsz=1280, helmet_conf=0.25, coco_conf=0.15, acc_every=3, acc_weights=None, stride=1, log=print):
    """stride>1: run the detectors on every Nth frame only and interpolate track boxes in between (faster on CPU, less precise).
    acc_every=0 disables the advisory accident model. The cache stores these settings and is ignored if they differ."""
    params = dict(imgsz=imgsz, helmet_conf=helmet_conf, coco_conf=coco_conf, acc_every=acc_every, stride=stride)
    if os.path.exists(cache):
        c = pickle.load(open(cache, "rb"))
        if c.get("params", dict(imgsz=1280, helmet_conf=0.25, coco_conf=0.15, acc_every=3, stride=1)) == params: return c
        log(f"cache {os.path.basename(cache)} was made with different settings -> re-running detectors")
    coco = YOLO(M("yolov8m.pt")); helm = YOLO(M("helmet", "best.pt"))
    accp = acc_weights or M("accident_eval", "weights", "epoch90.pt")
    acc = YOLO(accp) if acc_every and os.path.exists(accp) else None
    cap = cv2.VideoCapture(video)
    W, H, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 24.0
    out = dict(fps=fps, W=W, H=H, veh=[], head=[], acc=[], video=video, params=params)
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if i % stride:                                   # skipped frame, filled by interpolation afterwards
            out["veh"].append(None); out["head"].append(None); out["acc"].append([]); i += 1; continue
        r = coco.track(fr, conf=coco_conf, imgsz=imgsz, classes=list(COCO_IDS), tracker=TRACKER, persist=True, verbose=False)[0]
        v = []
        if r.boxes is not None and r.boxes.id is not None:
            for b, c, s, t in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.id.cpu().numpy()):
                v.append((int(t), COCO_IDS[int(c)], float(s), [float(x) for x in b]))
        h = []
        r = helm.track(fr, conf=helmet_conf, imgsz=imgsz, tracker=TRACKER, persist=True, verbose=False)[0]
        if r.boxes is not None and r.boxes.id is not None:
            for b, c, s, t in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.id.cpu().numpy()):
                nm = helm.names[int(c)]
                if nm in ("helmet", "head"):
                    h.append((int(t), "helmet" if nm == "helmet" else "not_helmet", float(s), [float(x) for x in b]))
        a = []
        if acc is not None and i % acc_every == 0:
            r = acc.predict(fr, conf=0.25, imgsz=640, verbose=False)[0]
            a = [(acc.names[int(c)], float(s), [float(x) for x in b]) for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        out["veh"].append(v); out["head"].append(h); out["acc"].append(a)
        i += 1
        if i % 20 == 0: log(f"{os.path.basename(video)} frame {i}")
    if stride > 1:
        for k in ("veh", "head"): out[k] = _interp(out[k], stride)
    pickle.dump(out, open(cache, "wb"))
    return out

if __name__ == "__main__":
    import sys, torch
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    run(sys.argv[1], sys.argv[2])
