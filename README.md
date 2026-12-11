# Diya Cotton Wick Detection & Counting

YOLOv8 and OpenCV scripts for detecting and counting diyas in images, videos, or a webcam stream.

## Contents

- `detect_and_count.py` — run detection and counting with OpenCV.
- `train.py` — train a YOLOv8 model.
- `best.pt` — trained model weights used by the detection script.

Datasets, source images, pretrained `yolov8n.pt` weights, virtual environments, and generated training/inference outputs are not included in this repository.

## Run detection

Install Python dependencies `ultralytics` and `opencv-python`, then run:

```bash
python detect_and_count.py --source path/to/image-or-folder
```

For webcam input:

```bash
python detect_and_count.py --source 0 --show
```

For video input:

```bash
python detect_and_count.py --source path/to/video.mp4 --show
```

Use `--weights path/to/weights.pt` to select a different model. Press `q` in the display window to quit.

## Training

To train, install `ultralytics`, place the dataset at `dataset/` with a compatible `dataset/data.yaml`, then run:

```bash
python train.py
```

The training script expects a CUDA-enabled GPU (`device=0`).
