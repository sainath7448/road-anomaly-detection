# DinoTitans - Road Anomaly Detection explained (Innodata Hackathon)

Voice: edge-tts en-US-AndrewNeural (+4% rate). Times are start of each scene in the final video.

## [0:00.0] e01

Welcome. This is a slide-by-slide walkthrough of our project, from team DinoTitans: explainable, open-set traffic anomaly detection for road surveillance.

## [0:10.4] e02

The idea: a road video goes in. The system spots unexpected or unsafe events and explains each alert in plain language: collisions, rider falls, missing helmets, triple riding, wrong-way driving and dropped cargo. Out come an annotated video and an event log.

## [0:27.5] e03

What makes it different? It is open-set, so dropped-object detection has no fixed class list. Every alert says why. Learned detectors feed transparent, tunable rules. It runs on a plain CPU and writes audit logs. Most systems only detect objects; this one reasons about events over time.

## [0:46.0] e04

Features, in plain words. Helmet counting is learned and counts unique riders. Collision and rider down are rules on tracks. Dropped object is open-set. Triple riding is three or more people on one motorcycle, wrong-way is against the traffic flow, and abrupt stop is a vehicle almost stopping within a fraction of a second.

## [1:06.2] e05

The process flow has six steps. Frames go in. Learned detectors find vehicles, persons and helmets. A history is built for every track. The rule engine finds events. The accident model only corroborates accident alerts. Each alert gets a reason, confidence and time on the overlay.

## [1:24.5] e06

These are real output frames: the road clip, with the collision and rider down in the event log, and the truck clip, with dropped cargo flagged as an obstruction.

## [1:34.4] e07

The architecture. A command-line script runs each video through three modules. detect stage runs the learned models with ByteTrack and caches the results. events dot py builds tracks, votes on helmets and applies the six rules. render dot py draws the overlay and writes H.264 with ffmpeg.

## [1:53.9] e08

How the rules decide. Collision: two tracked vehicles' boxes touch, were closing in, and then one loses at least seventy percent of its speed. Rider fall: a person's box turns from upright to lying, beside a motorcycle. Triple riding: three or more people on one motorcycle for six frames.

## [2:12.8] e09

Here the collision rule fires at two point seven seconds, and the rider-down rule at four point seven.

## [2:19.1] e10

Wrong-way: a vehicle's direction is compared with the local flow of other tracks, and flagged if it opposes at least eighty percent of them. Abrupt stop: speed drops below fifteen percent within about four tenths of a second. Dropped object: a static colour blob outside every detected box, unchanged for three quarters of a second beside a large vehicle. No object class is needed.

## [2:42.1] e11

The open-set rule catches the falling cargo at two point eight and four point zero seconds, without being trained on cargo.

## [2:50.1] e12

Helmet counting uses tracking and a vote. ByteTrack gives each head an id. A head counts only if it sits on a motorcycle, inside a person box, for at least eight frames. Per track we add up the model's confidence for each class, and the biggest total wins. A no-helmet verdict needs a big enough, unhidden head, or it stays unconfirmed.

## [3:10.3] e13

The technologies: Python and PyTorch on CPU, Ultralytics YOLOv8 for vehicles, helmets and the advisory accident model, ByteTrack, Hugging Face Hub for weights, OpenCV, NumPy and ffmpeg.

## [3:25.3] e14

Performance: CPU only. We measured about half a second per frame at default settings on an eight-core machine. Smaller input, no accident model and frame stride go faster, but can miss events. Results are cached, and no paid APIs are used.

## [3:41.1] e15

The results. Truck clip: two helmeted riders, and dropped cargo flagged twice. Road clip: thirteen helmeted riders, a collision and a rider down. A false obstruction alert and one doubtful no-helmet head are now filtered out. Triple riding and wrong-way never fired on the clips.

## [3:59.0] e16

The limits. Both clips are AI-generated with no ground truth, so we claim no accuracy. Rules and filters were tuned on them, and helmet counts are lower bounds. Triple riding and wrong-way are proven only on synthetic tests. Next: labelled real footage.

## [4:15.0] e17

Thank you. The code, README and annotated outputs are in our GitHub repository. Team DinoTitans.

