#!/usr/bin/env python3
"""Build narrated videos. usage: build.py demo|explainer [--tts]"""
import json, os, re, subprocess, sys
R = "/workspace/road-anomaly-detect"; B = f"{R}/demo_build"; FR = f"{B}/frames"; OUT = f"{R}/demo"
EDGE = "/workspace/innodata-demo/.venv/bin/edge-tts"
V1 = f"{R}/out/video1_annotated.mp4"; V2 = f"{R}/out/video2_annotated.mp4"
which = sys.argv[1]
def sh(*c): subprocess.run(c, check=True)
def dur(f): return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]))

# scene = dict(id, text, kind: img/clip, img/src/ss/to, zoom=(z0,fx0,fy0,z1,fx1,fy1))
S = json.load(open(f"{B}/src/{which}.json"))
os.makedirs(f"{B}/{which}/audio", exist_ok=True); os.makedirs(f"{B}/{which}/clips", exist_ok=True)
PAD0, PAD1 = 0.35, 0.45
srt, t0, vlist, alist = [], 0.0, [], []
def ts(x): return f"{int(x//3600):02d}:{int(x%3600//60):02d}:{x%60:06.3f}".replace(".", ",")
def chunks(text):
    sents = re.split(r"(?<=[.!?])\s+", text.strip()); out = []
    for s in sents:
        if len(s) <= 90: out.append(s); continue
        parts = re.split(r"(?<=[,;:])\s+", s); cur = ""
        for p in parts:
            if cur and len(cur) + len(p) > 90: out.append(cur); cur = p
            else: cur = (cur + " " + p).strip()
        if cur: out.append(cur)
    return out
for sc in S:
    sid = sc["id"]; mp3 = f"{B}/{which}/audio/{sid}.mp3"
    if "--tts" in sys.argv or not os.path.exists(mp3):
        import time
        for k in range(8):
            r = subprocess.run([EDGE, "--voice", "en-US-AndrewNeural", "--rate=+4%", "--text", sc["text"], "--write-media", mp3], capture_output=True)
            if r.returncode == 0 and os.path.exists(mp3) and os.path.getsize(mp3) > 1000: break
            time.sleep(4)
        else: raise SystemExit("tts failed " + sid)
    nd = dur(mp3); sc["nd"] = nd
    D = nd + PAD0 + PAD1; clip = f"{B}/{which}/clips/{sid}.mp4"
    if sc["kind"] == "img":
        z0, x0, y0, z1, x1, y1 = sc.get("zoom", (1.0, .5, .5, 1.06, .5, .5))
        e = lambda a, b: f"({a}+({b}-{a})*t/{D:.3f})"
        vf = (f"scale=w='1920*{e(z0,z1)}':h=-2:eval=frame:flags=bicubic,"
              f"crop=1920:1080:x='max(0,min(iw-1920,{e(x0,x1)}*iw-960))':y='max(0,min(ih-1080,{e(y0,y1)}*ih-540))',fps=30,format=yuv420p")
        sh("ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-t", f"{D:.3f}", "-i", f"{FR}/{sc['img']}", "-vf", vf,
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-t", f"{D:.3f}", clip)
    else:
        src = {"v1": V1, "v2": V2}[sc["src"]]; seg = sc["to"] - sc["ss"]
        speed = max(0.5, min(1.0, seg / D))
        if seg / speed > D: D = seg / speed
        seg_f = f"{B}/{which}/clips/{sid}_seg.mp4"
        sh("ffmpeg", "-y", "-loglevel", "error", "-ss", f"{sc['ss']}", "-t", f"{seg}", "-i", src, "-an",
           "-vf", f"setpts=PTS/{speed:.4f},fps=30,scale=1600:900:flags=bicubic", "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p", seg_f)
        fc = "[0:v][1:v]overlay=160:100:shortest=1,format=yuv420p[v]"
        sh("ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-t", f"{D:.3f}", "-i", f"{FR}/{sc['bg']}",
           "-stream_loop", "-1", "-i", seg_f, "-filter_complex", fc, "-map", "[v]", "-an",
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-t", f"{D:.3f}", clip)
        sc["speed"] = round(speed, 2)
    wav = f"{B}/{which}/audio/{sid}.wav"
    sh("ffmpeg", "-y", "-loglevel", "error", "-i", mp3, "-af", f"adelay={int(PAD0*1000)}|{int(PAD0*1000)},apad=whole_dur={D:.3f}", "-ar", "44100", "-ac", "1", "-t", f"{D:.3f}", wav)
    # subtitles
    ch = chunks(sc["text"]); tot = sum(len(c) for c in ch); cur = t0 + PAD0
    for c in ch:
        l = nd * len(c) / tot; srt.append((cur, cur + l, c)); cur += l
    sc["start"] = t0; sc["dur"] = D; t0 += D
    vlist.append(clip); alist.append(wav)
    print(sid, round(nd, 1), round(D, 1), sc.get("speed", ""))
name = {"demo": "DinoTitans_road_anomaly_demo", "explainer": "DinoTitans_road_anomaly_explainer"}[which]
os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/{name}.srt", "w") as f:
    for i, (a, b, c) in enumerate(srt, 1): f.write(f"{i}\n{ts(a)} --> {ts(b)}\n{c}\n\n")
with open(f"{B}/{which}/v.txt", "w") as f: f.write("".join(f"file '{x}'\n" for x in vlist))
with open(f"{B}/{which}/a.txt", "w") as f: f.write("".join(f"file '{x}'\n" for x in alist))
sh("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{B}/{which}/v.txt", "-c", "copy", f"{B}/{which}/video_all.mp4")
sh("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{B}/{which}/a.txt", "-c:a", "pcm_s16le", f"{B}/{which}/audio_all.wav")
title = {"demo": "DinoTitans - Road Anomaly Detection demo (Innodata Hackathon)", "explainer": "DinoTitans - Road Anomaly Detection explained (Innodata Hackathon)"}[which]
sh(f"{B}/src/mux.sh", which)
# script md
def fmt(x): return f"{int(x//60)}:{x%60:04.1f}"
with open(f"{OUT}/NARRATION_SCRIPT_{which}.md" if which != "demo" else f"{OUT}/NARRATION_SCRIPT.md", "w") as f:
    f.write(f"# {title}\n\nVoice: edge-tts en-US-AndrewNeural (+4% rate). Times are start of each scene in the final video.\n\n")
    for sc in S: f.write(f"## [{fmt(sc['start'])}] {sc['id']}\n\n{sc['text']}\n\n")
