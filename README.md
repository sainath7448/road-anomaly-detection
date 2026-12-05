# Context-Aware and Explainable Open-Set Traffic Anomaly Detection for Intelligent Road Surveillance

Detects, counts and **explains** helmet violations, accidents and other road anomalies in traffic video.
Every alert has a time, track ids, a 0-1 confidence and a plain-language reason (`events.json` / `events.csv`).

## What it detects
| Event | How | Type |
|---|---|---|
| Helmet / no helmet (per rider, unique count) | YOLOv8 head-level helmet model + ByteTrack, per-track confidence-weighted vote, rider filters (head on a motorcycle, inside a person box, long enough track; stricter gates for a *no-helmet* verdict, see below) | **learned** |
| Vehicles / persons / tracks | YOLOv8m (COCO) + ByteTrack | **learned** |
| Accident-model cue | YOLOv8x accident/injury model, every 3rd frame; used only to *corroborate* a heuristic alert (it is noisy alone) | learned, advisory |
| Collision | two tracked vehicles' boxes touch (IoU>=0.05, newly), keep overlapping, were closing in and lose >=70 % speed | heuristic |
| Rider fall | person box goes upright -> lying (aspect w/h <0.85 -> >1.1) next to a motorcycle | heuristic |
| Triple riding | 3+ persons associated with one motorcycle box for >=6 frames | heuristic |
| Wrong-way | track direction opposes >=80 % of other tracks passing through the same image cells (local flow field, so opposite carriageways are not mixed) | heuristic |
| Abrupt stop | moving vehicle (>=2.5 body-sizes/s) drops to <15 % speed within ~0.4 s mid-frame | heuristic |
| Dropped object / obstruction (open-set) | causal Lab background; static colour blob outside every detected box, unchanged >=0.75 s, appearing next to a large vehicle, and *not* in a spot a tracked vehicle/person occupied in the previous 4 s (ghost filter) | heuristic |

Overlay: YOLO-style boxes (`helmet 0.75` blue / `not_helmet 0.65` cyan), a count panel
(helmet / no helmet now|total, triple riding, wrong-way, accidents, anomalies), an event log, and a red
`ACCIDENT` / `ANOMALY` banner with timestamp and reason. Original audio is kept; output is H.264 yuv420p, same resolution.

## Demo videos
* **Demo (3:12, narrated):** [demo/DinoTitans_road_anomaly_demo.mp4](demo/DinoTitans_road_anomaly_demo.mp4)
* **Explainer (4:22, slide-by-slide, narrated):** [demo/DinoTitans_road_anomaly_explainer.mp4](demo/DinoTitans_road_anomaly_explainer.mp4)
* Subtitles (`.srt`) and narration scripts (`NARRATION_SCRIPT*.md`) are next to the videos. Voice: edge-tts `en-US-AndrewNeural`.

## Team DinoTitans
Indresh Elluru (Leader), Chava Venkata Prasanna Vineetha, Rakshitha Ummadisetti, Sesha Sainath Rekhapalli.

## Run
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt            # also needs ffmpeg on PATH
python download_models.py                  # fetches the pretrained weights into ./models
python detect_road_anomalies.py --input video.mp4 --output out/video_annotated.mp4 --conf 0.25
python detect_road_anomalies.py --input /path/to/videos/ --output out/      # every *.mp4 in a folder
python -m pytest -q tests                  # unit tests of every rule on synthetic data (no models needed)
```
Outputs next to `--output`: `*_events.json`, `*_events.csv`, `*_frame.jpg`, `*_summary.json`, and a detection cache
`*_cache.pkl` (stage 1; not committed). The cache records the detector settings and is ignored if they change; keep it to re-tune the
rules/overlay in seconds. The `out/` folder in this repo holds the annotated videos, events, summaries and key frames for the two
test clips (the clips themselves are not included).

Layout: `road_anomaly/detect_stage.py` (learned detectors + tracking, cached) -> `events.py` (helmet voting + rules) -> `render.py`.

## Speed options (CPU)
| Flag | Effect |
|---|---|
| `--imgsz 960` (default 1280) | smaller detector input; faster, small heads are found less reliably |
| `--no-accident` (or `--acc-every 0`) | skips the advisory accident model (the biggest model); accident alerts then lose their "corroborates" note |
| `--stride N` | runs the detectors on every Nth frame and linearly interpolates each track's box in between; rules that need fine timing (collision, abrupt stop) become less precise |

Measured on this box (8 vCPU Intel Xeon, **CPU only, no GPU**), 24 frames of the 1280x720 road clip, wall time of the whole command
including ~4 s fixed model loading/encoding (one frame costs ~4.0 s total):

| Settings | Wall time (24 frames) | ~Detector time per frame |
|---|---|---|
| default (`--imgsz 1280`, accident model every 3rd frame) | 16.3 s | ~0.53 s |
| `--imgsz 960 --no-accident` | 9.8 s | ~0.25 s |
| `--imgsz 960 --no-accident --stride 2` | 6.3 s | ~0.10 s |
| `--imgsz 640 --no-accident --stride 3` | 4.9 s | ~0.04 s |

These are single runs on a shared machine, so treat them as rough. (An earlier figure of "~10 s per frame" quoted for this project was
not reproduced and is withdrawn.) No GPU numbers were measured. A re-run from a warm cache takes about 11 s for the 12 s clip (rules + rendering only).

Effect of the speed options on the full 288-frame road clip (same box, wall time incl. loading), compared with the default settings
(collision 00:02.7, rider down 00:04.7, 13 riders with helmet, 0 no-helmet):

| Settings | Wall time | What changed |
|---|---|---|
| `--imgsz 960 --no-accident` | 77 s | collision and rider-down still found; 14 helmet riders; **1 no-helmet rider counted** (a different head, at 00:11.5, that the default size did not flag) |
| `--imgsz 960 --no-accident --stride 2` | 47 s | collision found; **rider-down was missed**; 12 helmet riders; 1 no-helmet at 00:09.8 |

So the faster modes trade away reliability, and the no-helmet verdicts are unstable between settings: treat them as unconfirmed. The default settings are the ones used for the shipped `out/` files.

## Rider counting rules (what is counted, what is not)
* A head track is only counted after >= 8 frames on a motorcycle, and only if the head sits inside a detected person box in >= 50 % of frames.
* Per track the model's confidence scores are summed per class (`helmet` vs `head`); the larger total wins.
* A **no-helmet** verdict is a violation claim, so it needs more evidence: head >= 20 px wide, a person box touching a motorcycle in >= 90 % of frames, and the rider hidden by a nearer car/bus/truck in <= 20 % of frames. Otherwise the track is *not counted* and is listed under `unconfirmed_head_tracks` in `*_summary.json` with the reason.
* These thresholds were set while looking at the two test clips (see Limits).

## Models and licences (as stated on their pages)
* Helmet: https://huggingface.co/JarvanLee/yolov8-helmet-violation-detection, licence **Apache-2.0** (classes helmet, head, person; `head` = no helmet).
* Accident (advisory only): https://huggingface.co/Enos-123/accident-evaluator-yolov8x, licence **MIT** (detected-injury, fire, smoke, low/medium/high severity).
* Vehicles/persons: Ultralytics YOLOv8m (COCO). Ultralytics publishes its code and pretrained YOLO weights under **AGPL-3.0** (or a commercial licence); check https://www.ultralytics.com/license before any commercial or closed-source use.
* Test clips: two short AI-generated clips supplied by the team (not redistributed here; one carries a KlingAI watermark).
* Model weights are not stored in this repo; `download_models.py` fetches them.

## Limits (read before trusting numbers)
* No ground truth exists for the AI-generated test clips, so **no accuracy, precision or recall is claimed**.
* The rule thresholds and the false-positive filters (ghost filter, no-helmet gates) were tuned on these two clips. They need re-tuning and proper evaluation on real, labelled CCTV before any real use.
* **Triple riding and wrong-way have never fired on real footage** (neither occurs in the clips). They are only exercised by the synthetic unit tests in `tests/test_rules.py`, which show the logic fires and does not false-fire on constructed tracks, not that it works on real video.
* Unique-rider counts depend on tracker identity; small/far riders are missed or split, so counts are rough. The stricter gates removed several short or unsupported head tracks (see Changelog) and may now under-count real riders.
* The accident model fires on ordinary motorcycles, so it is never used alone. The helmet model is trained on real photos; AI-generated footage is out of distribution.
* The dropped-object detector is colour-based. The ghost filter removes spots a tracked object just occupied, but changes of light or other effects can still fool it.
* CPU only, see timings above.

## Changelog: fixes made after the first demo run
Counts on the two test clips, before -> after (same cached detections, default settings). No ground truth, so "after" is not claimed to be more accurate, only that the known doubtful items are handled.

| | video1 (truck, 5 s) | video2 (road, 12 s) |
|---|---|---|
| Riders with helmet | 2 -> 2 | 18 -> 13 |
| Riders without helmet | 0 -> 0 | 1 -> 0 (head track #115 is now listed as *unconfirmed*: person box touches a motorcycle in only 82 % of frames) |
| Collision / rider down | - | 00:02.7 / 00:04.7 unchanged |
| Dropped object / obstruction | 00:02.8 and 00:04.0 unchanged | 00:05.3 removed (blob lay where tracked motorcycle #6 had been, ghost filter) |

* The 5 removed helmet tracks are 4 short fragments (4 to 6 frames) and 1 head that is not inside a person box. Several of these were probably re-identified duplicates of riders already counted, but some may be real riders, so the new count is a lower bound, not a verified number.
* Overlay text: the dark outline was drawn with a thicker stroke than the white text, which in this OpenCV build changes glyph spacing and left ghost characters; it is now drawn with the same stroke at 8 offsets.
* Added `tests/test_rules.py` (26 tests) and the `--stride` / `--no-accident` options.

