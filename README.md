# SignBridge

Webcam ASL fingerspelling recognizer and word builder.
A learning and communication aid — **not** a replacement for interpreters.

## How it works

1. **MediaPipe Hand Landmarker** detects 21 3-D landmarks per hand in each webcam frame.
2. **`hands.py`** normalizes those landmarks: shift the wrist to the origin, then scale so the wrist-to-middle-finger-base distance equals 1. This makes the 63-value feature vector hand-size- and position-independent.
3. A **RandomForest classifier** (trained by `train.py`) predicts the sign label from the feature vector.
4. `app.py` **smooths** predictions over a 10-frame window so flickery detections don't appear, and requires a letter to be held for **1 second** before it is appended to the word builder.

## Requirements

- Python 3.10 – 3.12 (MediaPipe does not yet support 3.13+)
- Webcam

## Setup

```bash
# 1. Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the MediaPipe hand landmark model (one-time, ~29 MB)
curl -Lo hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## Usage

### Step 1 — Collect training samples

```bash
python collect.py
```

- Press **a – z** to toggle recording that letter. Press the same key again to stop.
- Press **0** to record the `nothing` label (no sign / background).
- Samples are appended to `data/samples.csv` so you can run multiple sessions.
- Press **q** to quit. The terminal prints a count of samples per label.

**Tip:** Aim for 100–200 samples per label. Record `nothing` samples too — they help the model ignore idle hand positions.

### Step 2 — Train the model

```bash
python train.py
```

Prints a per-label classification report and saves `model.joblib`.

### Step 3 — Run the live app

```bash
python app.py
```

The OpenCV window shows:
- **Top area** — predicted letter and confidence percentage
- **Green bar** — hold progress (fills over 1 second; release to cancel)
- **Help bar** — `SPACE=space  BKSP=delete  C=clear  Q=quit`
- **Bottom bar** — the word/sentence being built

| Key | Action |
|---|---|
| `SPACE` | Insert a space |
| `BACKSPACE` | Delete last character |
| `c` | Clear all text |
| `q` | Quit |

## Project structure

```
signbridge/
├── hands.py          # Shared: landmark detection, feature normalization, drawing
├── collect.py        # Data collection: webcam → data/samples.csv
├── train.py          # Training: samples.csv → model.joblib
├── app.py            # Live recognition and word builder
├── data/
│   └── samples.csv   # Recorded landmark samples (created by collect.py)
├── model.joblib      # Trained classifier (created by train.py)
├── hand_landmarker.task  # MediaPipe model file (downloaded during setup)
├── screenshots/      # Bob/development screenshots for submission
└── requirements.txt
```

## Limits & roadmap

- **ASL only**, static handshapes (no J or Z, which require motion)
- Trained on a **single signer** — accuracy will vary for others
- Small vocabulary (letters + a handful of common signs)

**Roadmap:** motion-based signs (sequence model), multi-signer training data, testing with Deaf community members.

---

Built with [IBM Bob](https://www.ibm.com/products/bob).
