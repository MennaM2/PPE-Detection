# PPE Detection with YOLOv8

Object detection model that identifies Personal Protective Equipment (PPE) — helmets and
safety vests — in images and live webcam feeds, built with a custom-trained YOLOv8 model.

## Overview

This project trains a YOLOv8 object detector to recognize two classes of PPE (**Helmet**
and **Vest**) from a custom dataset. It includes scripts for preparing the dataset,
training the model, running inference on images, and running real-time detection from a
webcam.

## Problem Statement

Manually monitoring whether workers on a site are wearing proper safety equipment is slow
and error-prone. This project automates that check with a real-time object detector that
flags helmets and vests in a video/image feed.

## Dataset

Custom image dataset with YOLO-format bounding box labels for 2 classes: `Helmet` and
`Vest`. The dataset is not included in this repository (see below for how to add your
own). `prepare_dataset.py` automatically scans a `dataset/` folder for matching
image/label pairs and splits them 80/20 into train/validation sets.

## Methodology

1. **Data preparation** (`prepare_dataset.py`) — recursively finds all images and YOLO
   `.txt` labels under `dataset/`, matches them by filename, shuffles, and splits 80%
   train / 20% validation into `prepared_dataset/images/{train,val}` and
   `prepared_dataset/labels/{train,val}`.
2. **Training** (`train.py`) — fine-tunes a YOLOv8n (nano) model on the prepared dataset
   for 10 epochs at 416x416 resolution.
3. **Inference** (`predict.py`) — runs the trained model on a single image and saves the
   annotated result.
4. **Real-time detection** (`webcam.py`) — runs the trained model on a live webcam feed.

## Technologies Used

- Python
- Ultralytics YOLOv8
- OpenCV (webcam capture)

## Project Structure

```
PPE-Detection/
├── prepare_dataset.py     # splits dataset/ into train/val (80/20)
├── data.yaml               # dataset config (classes, paths)
├── train.py                 # trains YOLOv8n on the prepared dataset
├── predict.py               # runs inference on a single image
├── webcam.py                 # real-time detection from webcam
├── requirements.txt
└── README.md
```

> `dataset/`, `prepared_dataset/`, and `runs/` are intentionally excluded from the
> repository (see `.gitignore`) — they contain raw data and generated training artifacts,
> not source code.

## How to Install Dependencies

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

## How to Run

1. Put your labeled images and YOLO-format `.txt` labels anywhere under a `dataset/`
   folder (subfolders are fine — the script searches recursively).
2. Prepare the train/validation split:
   ```bash
   python prepare_dataset.py
   ```
3. Train the model:
   ```bash
   python train.py
   ```
4. Run inference on an image (edit the `source` path in `predict.py` to point to your test
   image, or the path to your trained weights if it differs):
   ```bash
   python predict.py
   ```
5. Run real-time detection from your webcam:
   ```bash
   python webcam.py
   ```

## Results

*(Add here once available: training epochs run, final mAP/precision/recall from your
`runs/detect/.../results.csv` or the training summary — do not guess, use your own
numbers.)*

## Conclusion

*(Fill in briefly once you have results — e.g. how well the model distinguishes
Helmet/Vest, and any limitations you observed.)*

## Future Improvements

- Train for more epochs and compare YOLOv8n vs. a larger variant (e.g. YOLOv8s).
- Expand the dataset and add more PPE classes (e.g. gloves, safety glasses).
- Evaluate on a held-out test set with a proper classification report.

## Sample Detection

![PPE Detection Sample](images/test.jpg)
![PPE Detection Sample](images/test2.jpg)
