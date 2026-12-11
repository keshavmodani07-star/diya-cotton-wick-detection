#!/usr/bin/env python3
"""OpenCV Diya Detection and Counting using YOLOv8."""
import os
import glob
import argparse

os.environ["YOLO_CONFIG_DIR"] = "/tmp/Ultralytics"
import cv2
from ultralytics import YOLO

def draw_boxes_and_count(frame, results):
    """Draw bounding boxes and count badge using OpenCV."""
    boxes = results[0].boxes
    count = len(boxes)
    for idx, box in enumerate(boxes, 1):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(frame, f"#{idx} Diya {conf:.2f}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

    # OpenCV Count Badge
    cv2.rectangle(frame, (10, 10), (250, 55), (30, 30, 30), -1)
    cv2.rectangle(frame, (10, 10), (250, 55), (0, 200, 100), 2)
    cv2.putText(frame, f"DIYA COUNT: {count}", (20, 42),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 120), 2)
    return frame, count

def main():
    parser = argparse.ArgumentParser(description="OpenCV Diya Detection & Counting")
    parser.add_argument("--source", default="dataset/test/images", help="Image, folder, video, or webcam (e.g. 0)")
    parser.add_argument("--weights", default="best.pt", help="Path to model weights")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--output", default="runs/detect_count", help="Output directory")
    parser.add_argument("--show", action="store_true", help="Display OpenCV window")
    args = parser.parse_args()

    model = YOLO(args.weights)
    os.makedirs(args.output, exist_ok=True)

    # Webcam or Video
    if args.source.isdigit() or args.source.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        out_path = os.path.join(args.output, "counted_output.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                 max(cap.get(cv2.CAP_PROP_FPS), 25.0),
                                 (int(cap.get(3)), int(cap.get(4))))
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            res = model(frame, conf=args.conf, verbose=False)
            frame, _ = draw_boxes_and_count(frame, res)
            writer.write(frame)
            if args.show:
                try:
                    cv2.imshow("Diya Detection & Counting", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                except cv2.error:
                    pass
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        print(f"Video saved to {out_path}")
        return

    # Image or Directory of Images
    files = sorted(glob.glob(os.path.join(args.source, "*.*"))) if os.path.isdir(args.source) else [args.source]
    for img_path in files:
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        res = model(frame, conf=args.conf, verbose=False)
        frame, count = draw_boxes_and_count(frame, res)
        save_path = os.path.join(args.output, f"counted_{os.path.basename(img_path)}")
        cv2.imwrite(save_path, frame)
        print(f"{os.path.basename(img_path)}: Detected {count} Diya(s) -> {save_path}")
        if args.show:
            try:
                cv2.imshow("Diya Detection & Counting", frame)
                if cv2.waitKey(0) & 0xFF == ord('q'):
                    break
            except cv2.error:
                pass
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
