# Hand-Gesturing — Hand Landmark Gesture Control

This project collects **hand landmarks** from a webcam (via MediaPipe), trains a **PyTorch MLP classifier**, and runs a real-time demo to recognize hand gestures and trigger actions (e.g., simulated lights).

---

## 1) Workflow Overview

1. **Generate dataset** (landmark CSV + example images)
2. **Train model** with `training.ipynb` and save checkpoint
3. **Run demo** with `gesture.py`

---

## 2) Requirements


```bash
uv pip install -r requirements.txt
```

---

## 3) Generate Landmark Data

### 3.1 Run data collection
Go to the `data/` folder and run:
```bash
cd data
```

```bash
python generate_landmark_data.py
```

This script opens the webcam and detects hand landmarks. When recording is enabled, it continuously writes samples to CSV.

### 3.2 How to record labels (important)
Press a key to **start recording** for the corresponding label:

- Press **`a`** → record **label 0**
- Press **`b`** → record **label 1**
- Press **`c`** → record **label 2**
- Press **`d`** → record **label 3**
- Press **`e`** → record **label 4**

Press the **same key again** to **stop recording** that label.

While recording is active, each frame with a detected hand writes one training sample.

### 3.3 Output
Data is saved as:
- Landmark CSV files (train/val/test)
- Example images (one per label) for reference

Typical output structure:
- `data2/landmarks_train.csv`
- `data2/landmarks_val.csv`
- `data2/landmarks_test.csv`
- `sign_imgs2/<label_name>.jpg`

CSV row format:
```
label, f1, f2, ..., f63
```
(63 features = 21 landmarks × (x, y, z))

---

## 4) Training

Open and run the notebook:

- `training.ipynb`

The notebook:
- Loads `landmarks_train.csv`, `landmarks_val.csv`, `landmarks_test.csv`
- Trains the model
- Saves the best model checkpoint (e.g., `best.pt`)

Make sure the saved model path matches what the demo script expects.

---

## 5) Real-time Demo

Run the demo:

```bash
python src/gesture.py
```

`gesture.py`:
- Opens the webcam
- Detects hand landmarks
- Loads the trained model checkpoint
- Predicts the gesture class in real time
- Executes the experimental/demo logic (e.g., toggling lights)

### CPU vs GPU model loading
If you trained on GPU but run inference on a CPU-only machine, load using CPU mapping:
```python
torch.load(model_path, map_location="cpu")
```

---

## 6) Tips for Better Accuracy

- Collect data with **diverse conditions**:
  - Different positions in frame (left/center/right)
  - Different distances (near/far)
  - Different lighting/backgrounds
  - (Optional) different hands/users
- Keep dataset **balanced** (similar samples per label).
- Avoid recording only long continuous sequences in one setting (too many near-duplicate frames).

---

## 7) Quick Start

1) Generate data:
```bash
cd data
python generate_landmark_data.py
```

2) Train model:
- Open `training.ipynb` and run all cells
- Save model to the expected path (example: `model/best.pt`)

3) Run demo:
```bash
python src/gesture.py
```

---

## 8) Repository Structure (example)

```
Hand-Gesturing/
├─ data/
│  ├─ generate_landmark_data.py
│  └─ hand_gesture.yaml
├─ data2/
│  ├─ landmarks_train.csv
│  ├─ landmarks_val.csv
│  └─ landmarks_test.csv
├─ sign_imgs2/
│  └─ *.jpg
├─ model/
│  ├─ best.pt
│  └─ training.ipynb
└─ src/
   ├─ gesture.py
   ├─ detect_simulation.py
   └─ model.py

```
