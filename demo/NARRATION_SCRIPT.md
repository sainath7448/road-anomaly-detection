# DinoTitans - Road Anomaly Detection demo (Innodata Hackathon)

Voice: edge-tts en-US-AndrewNeural (+4% rate). Times are start of each scene in the final video.

## [0:00.0] d01

Hello, we are team DinoTitans. This is the demo of our project: Context-Aware and Explainable Open-Set Traffic Anomaly Detection for Intelligent Road Surveillance.

## [0:10.9] d02

Road cameras record everything, but nobody can watch every feed. Helmet violations, accidents and dropped objects are noticed late, or not at all. And a bare alarm is not enough: a reviewer needs to know what happened, when, and why. Our system takes a road video and answers all three.

## [0:28.9] d03

Here is how it works. Learned YOLOv8 detectors with ByteTrack find and follow vehicles, riders and helmets. We keep a history for every track: its box, speed and shape over time. Transparent rules then look for collisions, rider falls, triple riding, wrong-way driving, abrupt stops and dropped objects. An accident model only double-checks accident alerts. Every alert comes out with a time, a confidence and a reason.

## [0:55.4] d04

Running it takes one command: an input video and an output path. This run reuses cached detections, so it finishes in about eleven seconds. A fresh run on an eight-core CPU takes about half a second per frame at default settings.

## [1:09.8] d05

The program prints a summary for the clip: two hundred eighty-eight frames, thirteen unique riders with helmets, none without, and two accidents. One head is listed as unconfirmed, with the reason.

## [1:21.8] d06

The event log lists every alert with its time, confidence and reason: the collision and the rider down, both backed up by the accident model.

## [1:30.7] d07

Now the road clip. Each rider gets a box, blue for helmet and cyan for no helmet, with the model's confidence. The panel at top left shows live counts.

## [1:41.1] d08

At two point seven seconds, two motorcycles touch and one loses seventy-nine percent of its speed. The red banner reports a collision, with its reason.

## [1:50.7] d09

At four point seven, a rider goes from upright to lying down next to the bike: rider down. An earlier version also raised a false obstruction alert here. The new ghost filter removes it.

## [2:02.4] d10

By the end, the system has counted thirteen unique riders with helmets. One bare head, half hidden behind a car, failed our stricter checks, so it is left unconfirmed instead of counted as a violation.

## [2:14.8] d11

Now the truck clip. Boxes fall off a truck. The model has no cargo class: the open-set check simply notices a static colour blob that stays put beside a large vehicle, and raises an obstruction alert at two point eight and again at four point zero seconds.

## [2:30.9] d12

Here are the results. A collision and a rider down in the road clip, dropped cargo in the truck clip, and the helmet counts for both. Triple riding and wrong-way driving did not occur in these clips. Those rules are proven only on synthetic unit tests.

## [2:45.9] d13

Now the limits. The clips are AI-generated with no ground truth, so we claim no accuracy. The rules were tuned on these two clips and need re-tuning on real footage. Next steps are labelled real video, proper evaluation and GPU inference.

## [3:01.1] d14

The code, README, annotated videos and event logs are in our public GitHub repository, with a script to download the models. Thank you, from team DinoTitans.

