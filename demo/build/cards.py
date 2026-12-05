from PIL import Image, ImageDraw, ImageFont
import textwrap, os
OUT = "/workspace/road-anomaly-detect/demo_build/frames"
SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; SANSB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"; MONOB = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
F = lambda p, s: ImageFont.truetype(p, s)
ORANGE = (232, 119, 34); BLUE = (30, 90, 180); INK = (24, 28, 36); GREY = (90, 96, 108)

def base(title):
    img = Image.new("RGB", (1920, 1080), (255, 255, 255)); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1920, 110], fill=(0, 0, 0)); d.text((70, 55), title, font=F(SANSB, 46), fill=(255, 255, 255), anchor="lm")
    d.text((1850, 55), "DinoTitans", font=F(SANS, 30), fill=(190, 195, 205), anchor="rm")
    for x in range(1920):
        t = x / 1919; d.line([x, 1066, x, 1080], fill=(int(30 + 202 * t), int(90 + 29 * t), int(180 - 146 * t)))
    return img, d

def wrap(d, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= width: cur = t
        else: lines.append(cur); cur = w
    return lines + [cur]

def bullets(d, items, x, y, width, size=40, gap=26, head=None):
    for h, body in items:
        d.rectangle([x, y + 8, x + 12, y + size + 2], fill=ORANGE)
        d.text((x + 34, y), h, font=F(SANSB, size), fill=INK); y += size + 12
        if body:
            for ln in wrap(d, body, F(SANS, size - 8), width - 34):
                d.text((x + 34, y), ln, font=F(SANS, size - 8), fill=GREY); y += size + 2
        y += gap
    return y

# ---- demo cards
img, d = base("The problem")
bullets(d, [("Cameras see everything, people cannot watch it all", "Helmet violations, accidents and objects dropped on the road are noticed late, or not at all."),
            ("A bare alarm is not enough", "A reviewer needs to know what happened, when, which vehicles were involved, and why the system thinks so."),
            ("Our system answers all three", "Road video in. Annotated video plus a timestamped, explained event log out.")], 110, 190, 1700, size=50, gap=40)
img.save(f"{OUT}/c_problem.png")

img, d = base("Limits and future work (honest)")
bullets(d, [("Test clips are AI-generated, with no ground truth", "So we claim no accuracy figures. The numbers shown are what the pipeline output, not a measured score."),
            ("Rules and filters were tuned on these two clips", "Thresholds need re-tuning on real CCTV. Triple riding and wrong-way never fired on the clips; they are only proven on synthetic unit tests."),
            ("Counts are rough", "The stricter rider filters dropped short or unsupported head tracks, so helmet counts are now lower bounds. One bare head stays unconfirmed."),
            ("Speed and next steps", "About half a second per frame on an 8-core CPU at default settings; faster modes lose some events. Next: GPU, labelled real footage, proper evaluation.")], 110, 170, 1700, size=46, gap=26)
img.save(f"{OUT}/c_limits.png")

# ---- explainer rule cards
def rulecard(name, title, rows):
    img, d = base(title); y = 150
    for h, tag, body in rows:
        d.rounded_rectangle([90, y, 1830, y + 250], radius=14, fill=(244, 245, 247))
        d.rectangle([90, y, 104, y + 250], fill=ORANGE)
        d.text((135, y + 22), h, font=F(SANSB, 48), fill=INK)
        d.text((1790, y + 36), tag, font=F(SANSB, 28), fill=BLUE if tag == "LEARNED" else ORANGE, anchor="ra")
        yy = y + 90
        for ln in wrap(d, body, F(SANS, 34), 1640): d.text((135, yy), ln, font=F(SANS, 34), fill=GREY); yy += 44
        y += 280
    img.save(f"{OUT}/{name}.png")

rulecard("c_rules1", "How the rules decide (1 of 2): accidents and riding", [
 ("Collision", "RULE", "Two tracked vehicles' boxes touch for the first time (overlap IoU of at least 0.05), keep overlapping, were closing in, and one then loses at least 70% of its speed. Example: box IoU 0.06 + speed drop 79%."),
 ("Rider fall", "RULE", "A person's box changes from upright to lying (width/height from under 0.85 to over 1.1) right next to a motorcycle. Example: aspect 0.55 to 1.37."),
 ("Triple riding", "RULE", "Three or more persons are associated with one motorcycle box for at least 6 frames.")])
rulecard("c_rules2", "How the rules decide (2 of 2): flow and the open set", [
 ("Wrong-way driving", "RULE", "A vehicle's direction of travel is compared with the local flow of other tracks passing through the same image cells. If it opposes at least 80% of them, it is flagged. Opposite carriageways are not mixed up."),
 ("Abrupt stop", "RULE", "A vehicle moving at 2.5 body-sizes per second or more drops below 15% of that speed within about 0.4 seconds, mid-frame."),
 ("Dropped object (open-set)", "RULE", "A background model finds a static colour blob outside every detected box. If it stays unchanged for at least 0.75 s next to a large vehicle, it is flagged. It needs no object class, so unknown objects count.")])

img, d = base("How helmet counting works")
steps = [("1  Detect", "The helmet model finds helmet, head (no helmet) and person boxes in every frame."),
         ("2  Track", "ByteTrack gives each head a track id, so one rider is not counted again each frame."),
         ("3  Filter", "A head must sit on a motorcycle, inside a person box, for at least 8 frames. A no-helmet verdict needs more: head 20 px or wider, rider not hidden."),
         ("4  Vote", "Per track, the model's confidence scores are added up for each class. The class with the biggest total wins, once the track has enough frames."),
         ("5  Count", "Unique riders with a helmet and without. Heads that fail the gates are listed as unconfirmed, not counted.")]
y = 140
for h, b in steps:
    d.rounded_rectangle([90, y, 1830, y + 162], radius=14, fill=(244, 245, 247)); d.rectangle([90, y, 104, y + 162], fill=BLUE)
    d.text((135, y + 20), h, font=F(SANSB, 44), fill=INK)
    yy = y + 78
    for ln in wrap(d, b, F(SANS, 32), 1640): d.text((135, yy), ln, font=F(SANS, 32), fill=GREY); yy += 40
    y += 178
img.save(f"{OUT}/c_helmet.png")

# ---- terminal
def term(name, lines, title="bash — road-anomaly-detection"):
    img = Image.new("RGB", (1920, 1080), (13, 17, 23)); d = ImageDraw.Draw(img)
    d.rounded_rectangle([110, 90, 1810, 990], radius=16, fill=(22, 27, 34), outline=(48, 54, 61), width=2)
    d.rounded_rectangle([110, 90, 1810, 140], radius=16, fill=(40, 46, 55)); d.rectangle([110, 120, 1810, 140], fill=(40, 46, 55))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]): d.ellipse([140 + i * 36, 105, 160 + i * 36, 125], fill=c)
    d.text((960, 115), title, font=F(SANS, 22), fill=(160, 168, 180), anchor="mm")
    y = 170; fm = F(MONO, 26)
    for kind, txt in lines:
        col = {"p": (126, 231, 135), "c": (230, 237, 243), "o": (201, 209, 217), "k": (255, 166, 87), "h": (121, 192, 255)}[kind]
        if kind == "p":
            d.text((140, y), "$ ", font=F(MONOB, 26), fill=col); x = 140 + d.textlength("$ ", font=fm); col = (230, 237, 243)
            for ln in wrap_mono(d, txt, fm, 1620 - 40): d.text((x, y), ln, font=fm, fill=col); y += 36
        else:
            for ln in wrap_mono(d, txt, fm, 1620): d.text((140, y), ln, font=fm, fill=col); y += 36
        y += 10 if kind == "p" else 0
    img.save(f"{OUT}/{name}.png")

def wrap_mono(d, text, font, width):
    out, cur = [], ""
    for w in text.split(" "):
        t = (cur + " " + w) if cur else w
        if d.textlength(t, font=font) <= width: cur = t
        else: out.append(cur); cur = "  " + w
    return out + [cur]

R = "/tmp/rerun2/"
cmd = "python detect_road_anomalies.py --input input/video2.mp4 --output out/video2_annotated.mp4"
runlog = [l for l in open(R + "run.log").read().replace("\t", "  ").split("\n") if l.strip()]
evlog = [l for l in open(R + "events.log").read().split("\n") if l.strip()]
term("t1", [("p", "time " + cmd)])
term("t2", [("p", "time " + cmd)] + [("o", l) for l in runlog] )
term("t3", [("p", "time " + cmd)] + [("o", l) for l in runlog] +
     [("p", "python -c \"import json; [print(e['time'], e['type'], e['confidence'], e['reason']) for e in json.load(open('out/video2_annotated_events.json'))]\"")] + [("o", l) for l in evlog])
print("ok")

def bg(name, title, sub):
    img = Image.new("RGB", (1920, 1080), (13, 17, 23)); d = ImageDraw.Draw(img)
    d.text((160, 52), title, font=F(SANSB, 34), fill=(230, 237, 243), anchor="lm")
    d.text((1760, 52), sub, font=F(SANS, 26), fill=(160, 168, 180), anchor="rm")
    d.rectangle([156, 96, 1764, 1004], outline=(48, 54, 61), width=2)
    img.save(f"{OUT}/{name}.png")
bg("bg_v2", "Road clip (video2, 12 s)", "AI-generated test clip · annotated output of our pipeline")
bg("bg_v1", "Truck clip (video1, 5 s)", "AI-generated test clip · annotated output of our pipeline")

# ---- results / perf / frames cards (new numbers)
img, d = base("Results")
rows=[("", "video1: truck clip (5 s)", "video2: road clip (12 s)"),("Frames @ 24 fps","121","288"),("Riders with helmet","2","13"),("Riders without helmet","0","0 (1 head left unconfirmed)"),
      ("Accidents","0","Collision 00:02.7, rider down 00:04.7"),("Dropped object","Cargo 00:02.8 and 00:04.0","0"),("Triple riding / wrong-way","0 / 0","0 / 0")]
y=170; cw=[560,540,620]
for i,r in enumerate(rows):
    x=100; h=100
    if i==0: d.rectangle([100,y,1820,y+h],fill=(0,0,0))
    elif i%2==0: d.rectangle([100,y,1820,y+h],fill=(244,245,247))
    for j,c in enumerate(r):
        f=F(SANSB,34) if (i==0 or j==0) else F(SANS,34)
        d.text((x+20,y+h//2),c,font=f,fill=(255,255,255) if i==0 else INK,anchor="lm"); x+=cw[j]
    y+=h
d.text((100,960),"AI-generated clips, no ground truth: no accuracy is claimed. Thresholds were tuned on these two clips.",font=F(SANS,28),fill=GREY)
img.save(f"{OUT}/c_results.png")

img, d = base("Cost and performance (measured, CPU only)")
rows=[("Settings","24 frames","per frame"),("default: 1280 px + accident model","16.3 s","~0.53 s"),("960 px, no accident model","9.8 s","~0.25 s"),("960 px, no accident, stride 2","6.3 s","~0.10 s"),("640 px, no accident, stride 3","4.9 s","~0.04 s")]
y=170; cw=[1000,350,350]
for i,r in enumerate(rows):
    x=100; h=100
    if i==0: d.rectangle([100,y,1820,y+h],fill=(0,0,0))
    elif i%2==0: d.rectangle([100,y,1820,y+h],fill=(244,245,247))
    for j,c in enumerate(r):
        d.text((x+20,y+h//2),c,font=F(SANSB if i==0 else SANS,34),fill=(255,255,255) if i==0 else INK,anchor="lm"); x+=cw[j]
    y+=h
for k,t in enumerate(["8-core Intel Xeon, CPU only, no GPU measured. Wall time includes about 4 s of model loading.",
                      "Faster modes cost reliability: on the full road clip, stride 2 missed the rider-down event.",
                      "Detections are cached, so re-running the rules and overlay takes about 11 s. No paid APIs."]):
    d.text((100,730+k*60),t,font=F(SANS,30),fill=GREY)
img.save(f"{OUT}/c_perf.png")

img, d = base("Real output frames from the pipeline")
a=Image.open("/workspace/road-anomaly-detect/out/video2_annotated_frame.jpg").resize((900,506)); b=Image.open("/workspace/road-anomaly-detect/out/video1_annotated_frame.jpg").resize((900,506))
img.paste(a,(60,260)); img.paste(b,(960,260))
d.text((60,200),"Road clip: collision and rider down",font=F(SANSB,34),fill=INK); d.text((960,200),"Truck clip: dropped cargo flagged as obstruction",font=F(SANSB,34),fill=INK)
d.text((60,800),"Count panel, red banner with time and reason, and the event log are drawn on every output video.",font=F(SANS,32),fill=GREY)
d.text((60,850),"Both clips are AI-generated (the truck clip carries a KlingAI watermark).",font=F(SANS,32),fill=GREY)
img.save(f"{OUT}/c_frames.png")
