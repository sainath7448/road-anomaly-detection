#!/usr/bin/env python3
"""Context-Aware and Explainable Open-Set Traffic Anomaly Detection for Intelligent Road Surveillance.

python detect_road_anomalies.py --input video.mp4 --output out/video_annotated.mp4 [--conf 0.25]
python detect_road_anomalies.py --input videos_dir/ --output out_dir/
Writes <output>, <output stem>_events.json / _events.csv, <output stem>_frame.jpg, <output stem>_summary.json
"""
import argparse, collections, csv, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from road_anomaly import detect_stage, events as E, render as R


def process(video, output, conf, imgsz, acc_every, stride=1, log=print):
    stem = os.path.splitext(output)[0]; os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    data = detect_stage.run(video, stem + "_cache.pkl", imgsz=imgsz, helmet_conf=conf, acc_every=acc_every, stride=stride, log=log)
    ev, ctx = E.analyse(video, data)
    R.render(video, data, ev, ctx, output, stem + "_frame.jpg")
    rows = [dict(time=e["time"], time_s=e["time_s"], frame=e["frame"], type=e["type"], track_ids=";".join(map(str, e["tracks"])),
                 confidence=e["confidence"], reason=e["reason"]) for e in ev]
    json.dump(rows, open(stem + "_events.json", "w"), indent=2)
    with open(stem + "_events.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["time", "time_s", "frame", "type", "track_ids", "confidence", "reason"]); w.writeheader(); w.writerows(rows)
    fin = ctx["helmet_final"]; c = collections.Counter(e["type"] for e in ev)
    summ = dict(video=os.path.basename(video), frames=len(data["veh"]), fps=data["fps"],
                unique_riders_with_helmet=sum(1 for v in fin.values() if v == "helmet"),
                unique_riders_without_helmet=sum(1 for v in fin.values() if v == "not_helmet"),
                triple_riding=c["triple_riding"], wrong_way=c["wrong_way"], accidents=c["collision"] + c["rider_fall"],
                anomalies=c["abrupt_stop"] + c["debris"], event_counts=dict(c),
                unconfirmed_head_tracks=ctx["helmet_rejected"])
    json.dump(summ, open(stem + "_summary.json", "w"), indent=2); print(json.dumps(summ)); return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--conf", type=float, default=0.25, help="helmet detector confidence threshold")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--acc-every", type=int, default=3, help="run learned accident model every N frames (0=off)")
    ap.add_argument("--stride", type=int, default=1, help="run the detectors on every Nth frame and interpolate between (CPU speed-up)")
    ap.add_argument("--no-accident", action="store_true", help="skip the advisory accident model (same as --acc-every 0)")
    a = ap.parse_args()
    if a.no_accident: a.acc_every = 0
    if os.path.isdir(a.input):
        for v in sorted(glob.glob(os.path.join(a.input, "*.mp4"))):
            process(v, os.path.join(a.output, os.path.basename(v).replace(".mp4", "_annotated.mp4")), a.conf, a.imgsz, a.acc_every, a.stride)
    else:
        process(a.input, a.output, a.conf, a.imgsz, a.acc_every, a.stride)

if __name__ == "__main__":
    main()
