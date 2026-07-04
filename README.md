# SignSpeak

Real-time Sign Language (SL) fingerspelling recognition, straight from your webcam — converted to text and read aloud.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Platform](https://img.shields.io/badge/platform-Windows%2011-lightgrey)
![Status](https://img.shields.io/badge/status-in%20development-yellow)


## Overview

SignSpeak watches a region of your webcam feed, classifies the hand shape shown against the 26 SL alphabet letters plus `space` and `del`, and builds up text on screen as you sign — which you can then have read aloud via text-to-speech.

It ships with **two independent training pipelines**: a CNN built on TensorFlow/Keras (the primary path), and a classical computer-vision fallback (HOG features + Random Forest/SVM via scikit-learn) for environments where TensorFlow won't install cleanly.

## Features

- Real-time hand-sign classification from a live webcam feed
- Adjustable detection-sensitivity slider
- Live confidence bar and FPS counter
- Text-to-speech playback of recognized text
- Save recognized text to a `.txt` file
- Built-in training-data collector — capture your own labeled images directly from the app
- Timestamped detection history log
- Light/dark theme toggle
- Hot-reload a newly trained model without restarting the app
- Keyboard shortcuts for the most common actions
- A TensorFlow-free fallback training pipeline for constrained environments

## Project Structure

```
SI/
├── signspeak.py                # Main application — GUI, webcam capture, real-time recognition
├── model_trainer.py            # Primary trainer — TensorFlow/Keras CNN
├── train_model_sklearn.py      # Fallback trainer — scikit-learn (no TensorFlow required)
├── lightweight_alternative.py  # Shared preprocessing/model module used by the fallback trainer
├── fix_legacy_model.py         # One-time repair tool for Keras-version-incompatible model files
├── requirements.txt            # Python dependencies
│
├── dataset/                    # Your captured training images (built via the app)
│   ├── A/
│   ├── B/
│   ├── ...
│   ├── del/
│   └── space/
│
├── asl_model.keras             # [generated] Trained CNN model
├── label_map.json              # [generated] Class index → letter mapping
├── training_meta.json          # [generated] Training environment metadata
├── training_history.png        # [generated] Accuracy/loss curves
├── confusion_matrix.png        # [generated] Per-letter confusion matrix
└── training_log.csv            # [generated] Per-epoch training metrics
```

## Requirements

- Python **3.10 or 3.11** (TensorFlow's official Windows wheels only support these — 3.12+ will cause install failures)
- A webcam
- Windows 11 (commands below use `cmd.exe`; the app itself runs cross-platform)

## Installation

```cmd
cd path\to\SI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```


If you only want the TensorFlow-free fallback path, you can skip `tensorflow` and `h5py`.

> Remember to run `venv\Scripts\activate` every time you open a new terminal — installed packages live inside the venv, not globally.

## Usage

**1. Run the app**
```cmd
python signspeak.py
```

**2. Collect training data**
Start the camera, choose a letter in the Training Data Collector dropdown, and click **📸 Capture** (or press `S`) repeatedly — vary hand position, angle, and lighting. Images save to `dataset/<letter>/`.

**3. Train a model**

CNN (recommended):
```cmd
python model_trainer.py dataset --epochs 30
```
Produces `asl_model.keras`, `label_map.json`, `training_meta.json`, `training_history.png`, `confusion_matrix.png`, and `training_log.csv`.

TensorFlow-free fallback:
```cmd
python train_model_sklearn.py dataset
```
Produces `asl_model_sklearn.pkl`, `label_map_sklearn.json`, and `confusion_matrix_sklearn.png`. Requires wiring `signspeak.py` to use `lightweight_alternative.py`'s `load_model_sklearn()` / `predict_with_sklearn()` instead of the TensorFlow model — see that file's docstring for the exact snippet.

**4. Pick up a new model without restarting**
Click **🔄 Reload Model** in the app.

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Space` | Speak the recognized text |
| `C` | Clear the recognized text |
| `S` | Capture a training image for the currently selected label |

## How It Works

**Preprocessing** (identical at both training and inference time — this consistency is what the model actually depends on):
1. Convert the region of interest to grayscale
2. Gaussian blur (5×5)
3. Otsu threshold → binary hand silhouette
4. Resize to 64×64
5. Normalize to `[0, 1]`

**CNN architecture:** three `Conv2D → BatchNorm → MaxPool` blocks, followed by `Flatten → Dense(256) → Dropout(0.5) → Dense(28, softmax)`.

**Training pipeline:** stratified train/validation/test split, data augmentation (rotation/shift/zoom), class weighting for imbalanced captures, early stopping, learning-rate reduction on plateau, and a per-class classification report + confusion matrix on every run.

## Limitations

- **`J` and `Z` involve motion** in real SL fingerspelling; this system classifies single static frames, so it can only recognize a fixed pose approximation for these two letters. Reliable recognition would need temporal modeling (e.g. a frame sequence or optical flow), which isn't implemented here.
- **Fingerspelling only** — this recognizes individual letters, not full SL, which has its own grammar, classifiers, and non-manual signals (facial expression, spatial referencing) that letter-by-letter spelling doesn't capture.
- **Lighting- and background-sensitive** — Otsu thresholding assumes reasonable contrast between hand and background; a cluttered or low-contrast scene will degrade the binary silhouette the model sees.
- **Single hand, fixed ROI box** — the recognized region is a fixed box in the center of frame, not a hand-tracking system.
- The scikit-learn fallback trades accuracy for portability; expect it to plateau below a well-trained CNN on this many classes.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: ml_dtypes._ml_dtypes_ext`, matplotlib circular import, or missing `optree` | Corrupted/incomplete package install | Rebuild the venv clean: uninstall the affected package(s), `pip cache purge`, reinstall |
| `TypeError: ...BatchNormalization...renorm...` | Model was saved under a different Keras version than is currently installed | Run `python fix_legacy_model.py asl_model.h5`, or retrain |
| App reports "running untrained" | No model file found, or the one found failed to load | Check the console output — it names the specific cause |
| `TensorFlow GPU support is not available on native Windows...` | Expected behavior for TF ≥ 2.11 on native Windows | Training runs on CPU; use WSL2 or the `tensorflow-directml-plugin` for GPU acceleration |
| `ModuleNotFoundError` for `cv2`/`tensorflow`/etc. after reopening a terminal | venv not activated in the new terminal | Run `venv\Scripts\activate` first |

## Roadmap

- Temporal modeling to properly support `J` and `Z`
- Word-level suggestions/autocomplete
- Larger, more diverse training set
- Packaged standalone executable for easier distribution

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## Acknowledgments

TensorFlow/Keras for the CNN training and inference pipeline
OpenCV for webcam capture and image preprocessing
scikit-learn and scikit-image for the TensorFlow-free fallback pipeline
Tkinter for the desktop GUI

## Author:
**Dipjyoti Naskar** — BCA Graduate, MCA Student  
📍 Kolkata, India