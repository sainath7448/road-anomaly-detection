"""Stage 3 - draw boxes, count panel, event log and red alert banner; encode H.264 + original audio."""
import collections, os, subprocess, tempfile
import cv2
from .events import ACCIDENT_TYPES, ANOMALY_TYPES

BLUE, CYAN, RED, ORANGE = (235, 110, 20), (230, 220, 30), (40, 40, 235), (0, 140, 255)
NAMES = {"no_helmet": "NO HELMET", "triple_riding": "TRIPLE RIDING", "wrong_way": "WRONG WAY", "collision": "COLLISION",
         "rider_fall": "RIDER DOWN", "abrupt_stop": "ABRUPT STOP", "debris": "OBSTRUCTION"}
BANNER_S = 2.5


def txt(im, s, p, fs, col=(255, 255, 255), th=1):
    """Crisp text with a 1 px dark outline. The outline is the SAME glyphs/thickness drawn at 8 offsets (drawing it with a
    thicker stroke changes the glyph advance in newer OpenCV builds and leaves ghost characters)."""
    for dx, dy in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        cv2.putText(im, s, (p[0] + dx, p[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(im, s, p, cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)


def label_box(im, b, lab, col, fs, th):
    p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
    cv2.rectangle(im, p1, p2, col, max(2, th + 1))
    (tw, tt), bl = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, fs, th); ty = max(p1[1], tt + bl + 2)
    cv2.rectangle(im, (p1[0], ty - tt - bl - 2), (p1[0] + tw + 4, ty), col, -1)
    cv2.putText(im, lab, (p1[0] + 2, ty - bl), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)


def render(video, data, events, ctx, out_path, frame_jpg=None):
    fps, W, H = data["fps"], data["W"], data["H"]
    fin, first, hbox, tracks = ctx["helmet_final"], ctx["helmet_first"], ctx["helmet_boxes"], ctx["tracks"]
    cap = cv2.VideoCapture(video)
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    fs = max(0.6, H / 720 * 0.72); th = max(1, round(H / 540)); best = (-1, None)
    f = 0
    while True:
        ok, im = cap.read()
        if not ok: break
        # helmet boxes of this frame
        cur = collections.Counter()
        for t, cl in fin.items():
            if f in hbox[t]:
                _, s, b = hbox[t][f]; cur[cl] += 1
                label_box(im, b, f"{cl} {s:.2f}", BLUE if cl == "helmet" else CYAN, fs, th)
        # event highlights
        active = []
        for e in events:
            span = e.get("span", (e["frame"], e["frame"] + int((BANNER_S + 1.0) * fps)))
            persist = e["type"] == "wrong_way"
            if e["type"] == "no_helmet": continue
            on = (e["frame"] <= f <= span[1]) if not persist else (e["frame"] <= f)
            if e["type"] in ACCIDENT_TYPES | ANOMALY_TYPES and e["frame"] <= f <= e["frame"] + int(BANNER_S * fps): active.append(e)
            if not on: continue
            col = RED if e["type"] in ACCIDENT_TYPES | ANOMALY_TYPES else ORANGE
            if e["type"] == "debris":
                label_box(im, e["box"], NAMES[e["type"]], col, fs, th); continue
            for t in e["tracks"]:
                if f in tracks[t]: label_box(im, tracks[t][f], f"{NAMES[e['type']]} #{t}", col, fs, th)
        done = [e for e in events if e["frame"] <= f]
        c = collections.Counter(e["type"] for e in done)
        cum = collections.Counter(fin[t] for t, ff in first.items() if t in fin and ff <= f)
        # panel
        pw, ph = int(W * 0.31), int(H * 0.37)
        ov = im.copy(); cv2.rectangle(ov, (8, 8), (8 + pw, 8 + ph), (20, 20, 20), -1); cv2.addWeighted(ov, 0.72, im, 0.28, 0, im)
        lh = int(ph / 9.3); y = 8 + lh
        txt(im, "ROAD ANOMALY MONITOR", (18, y), fs * 0.9, (255, 255, 255), th + 1)
        rows = [("Helmet", cur["helmet"], cum["helmet"], BLUE), ("No helmet", cur["not_helmet"], cum["not_helmet"], CYAN)]
        txt(im, "now|total", (18 + int(pw * 0.62), y), fs * 0.55, (200, 200, 200), th)
        for n, a, b, col in rows:
            y += lh; cv2.rectangle(im, (18, y - lh // 2), (18 + lh // 2, y), col, -1); txt(im, f"{n}: {a} | {b}", (18 + lh // 2 + 8, y), fs * 0.85, (255, 255, 255), th)
        for n, v in [("Triple riding", c["triple_riding"]), ("Wrong-way", c["wrong_way"]),
                     ("Accidents", c["collision"] + c["rider_fall"]), ("Anomalies", c["abrupt_stop"] + c["debris"])]:
            y += lh; txt(im, f"{n}: {v}", (18, y), fs * 0.85, (80, 80, 255) if v and n in ("Accidents", "Anomalies") else (255, 255, 255), th)
        # event log (non-helmet events + no-helmet), last 4
        logev = [e for e in done][-4:]
        if logev:
            lw = int(W * 0.50); lhh = int(lh * 0.85) * (len(logev) + 1)
            ov = im.copy(); cv2.rectangle(ov, (8, H - 8 - lhh), (8 + lw, H - 8), (20, 20, 20), -1); cv2.addWeighted(ov, 0.72, im, 0.28, 0, im)
            yy = H - 8 - lhh + int(lh * 0.7); txt(im, "EVENT LOG", (18, yy), fs * 0.7, (200, 200, 200), th)
            for e in logev:
                yy += int(lh * 0.85); col = (90, 90, 255) if e["type"] in ACCIDENT_TYPES | ANOMALY_TYPES else (0, 170, 255)
                txt(im, f"{e['time']} {NAMES[e['type']]} #{','.join(map(str, e['tracks'])) or '-'}", (18, yy), fs * 0.72, col, th)
        # banner
        if active:
            e = active[-1]; bh = int(H * 0.11)
            ov = im.copy(); cv2.rectangle(ov, (int(W * 0.34), 8), (W - 8, 8 + bh), (0, 0, 200), -1); cv2.addWeighted(ov, 0.85, im, 0.15, 0, im)
            lab = "ACCIDENT" if e["type"] in ACCIDENT_TYPES else "ANOMALY"
            txt(im, f"{lab} {e['time']}  ({NAMES[e['type']]})", (int(W * 0.35), 8 + int(bh * 0.48)), fs * 0.95, (255, 255, 255), th + 1)
            r = e["reason"].split(";")[0]
            txt(im, r[:int(W * 0.64 / (fs * 0.62 * 16))], (int(W * 0.35), 8 + int(bh * 0.86)), fs * 0.62, (255, 255, 255), th)
        score = sum(cur.values()) + 3 * len(active)
        if score > best[0]: best = (score, im.copy())
        vw.write(im); f += 1
    vw.release(); cap.release()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", tmp, "-i", video, "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "copy", "-movflags", "+faststart", "-shortest", out_path], check=True)
    os.remove(tmp)
    if frame_jpg: cv2.imwrite(frame_jpg, best[1], [cv2.IMWRITE_JPEG_QUALITY, 92])
