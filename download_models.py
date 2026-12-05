"""Fetch the pretrained weights used by the pipeline into ./models (COCO YOLOv8m comes from Ultralytics)."""
import os, shutil
from huggingface_hub import hf_hub_download
here = os.path.dirname(os.path.abspath(__file__)); m = os.path.join(here, "models")
os.makedirs(os.path.join(m, "helmet"), exist_ok=True)
p = hf_hub_download("JarvanLee/yolov8-helmet-violation-detection", "weights/best.pt"); shutil.copy(p, os.path.join(m, "helmet", "best.pt"))
hf_hub_download("Enos-123/accident-evaluator-yolov8x", "weights/epoch90.pt", local_dir=os.path.join(m, "accident_eval"))
if not os.path.exists(os.path.join(m, "yolov8m.pt")):
    from ultralytics import YOLO; YOLO("yolov8m.pt"); 
    if os.path.exists("yolov8m.pt"): shutil.move("yolov8m.pt", os.path.join(m, "yolov8m.pt"))
print("models ready in", m)
