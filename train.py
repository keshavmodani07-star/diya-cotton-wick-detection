#!/usr/bin/env python3
"""YOLOv8 Training Script for Diya Detection (150 Epochs, Batch 50, RTX 3050 GPU)."""
import os
import shutil

os.environ["YOLO_CONFIG_DIR"] = "/tmp/Ultralytics"
from ultralytics import YOLO

def train():
    print("Starting YOLOv8 training (epochs=150, batch=50, device=0 GPU)...")
    model = YOLO("yolov8n.pt")
    model.train(
        data="dataset/data.yaml",
        epochs=150,
        batch=50,
        imgsz=512,
        device=0,
        project="runs/train",
        name="diya_yolov8n",
        exist_ok=True,
        workers=2,
    )
    shutil.copy2("runs/train/diya_yolov8n/weights/best.pt", "best.pt")
    print("Training finished! Best weights saved to best.pt")

if __name__ == "__main__":
    train()
