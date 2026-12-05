import json, subprocess, os, sys, time
which = sys.argv[1]; B = "/workspace/road-anomaly-detect/demo_build"
os.makedirs(f"{B}/{which}/audio", exist_ok=True); tot = 0
for sc in json.load(open(f"{B}/src/{which}.json")):
    mp3 = f"{B}/{which}/audio/{sc['id']}.mp3"
    for k in range(8):
        subprocess.run(["/workspace/innodata-demo/.venv/bin/edge-tts", "--voice", "en-US-AndrewNeural", "--rate=+4%", "--text", sc["text"], "--write-media", mp3], capture_output=True)
        if os.path.exists(mp3) and os.path.getsize(mp3) > 1000: break
        time.sleep(3)
    d = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp3])); tot += d + .8
    print(sc["id"], round(d, 1), len(sc["text"].split()))
print("total", round(tot))
