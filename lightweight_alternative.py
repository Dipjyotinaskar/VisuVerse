# lightweight_alternative.py
"""
SignSpeak Lightweight Alternative (no TensorFlow required)

If you're having trouble installing TensorFlow, this module provides a
classical computer-vision fallback: HOG features + Random Forest / SVM
instead of a CNN.

Setup:
    pip install opencv-python numpy pillow pyttsx3 scikit-learn scikit-image matplotlib

Usage:
    1. Capture training images the normal way (SignSpeak's Training Data
       Collector panel), building the same dataset/<label>/ folder structure.
    2. Run:  python train_model_sklearn.py dataset
       This produces asl_model_sklearn.pkl
    3. Wire the app up using load_model_sklearn() / predict_with_sklearn()
       below — see the example at the bottom of this file.

Honest expectation-setting: HOG + RF/SVM is a legitimate, well-established
approach, but it will generally not match a well-trained CNN's ceiling on
a 28-class fine-grained hand-shape task. Treat this as a solid fallback
that sidesteps TensorFlow entirely, not a strict upgrade — if you get the
TF venv sorted out later, the CNN scripts will likely out-perform this.
"""

import os
import pickle
import numpy as np
import cv2

try:
    from skimage.feature import hog
except ImportError as e:
    raise ImportError(
        "This module needs scikit-image for feature extraction.\n"
        "Install it with: pip install scikit-image"
    ) from e

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# ============================================================
# SHARED CONSTANTS
# CAPTURE_SIZE must match roi_size in signspeak.py's video_capture().
# Keeping these constants and the preprocessing function in ONE shared
# module (imported by both the trainer and the app) means training and
# inference can never quietly drift apart — that mismatch was the root
# cause of the accuracy problems in the TensorFlow version.
# ============================================================

CAPTURE_SIZE = 224
IMG_SIZE = 64

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)


def preprocess_image(image):
    """
    Takes a BGR or grayscale image (as read by cv2). Returns a clean
    (IMG_SIZE, IMG_SIZE) binary silhouette normalized to 0.0-1.0.

    Identical pipeline to preprocess_frame() in signspeak.py: blur ->
    Otsu threshold -> resize -> normalize.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    resized = cv2.resize(thresh, (IMG_SIZE, IMG_SIZE))

    return resized / 255.0


def extract_features(processed_image):
    """
    Converts a preprocessed (IMG_SIZE, IMG_SIZE) silhouette into a HOG
    feature vector (1764-dim with the default parameters below).

    Why HOG instead of flattening: raw pixels give the classifier no
    notion of edges or shape, just 4096 unordered intensity values. HOG
    encodes edge-orientation patterns instead — exactly the information
    that distinguishes hand shapes — and works especially well here
    because the Otsu threshold already gives a clean binary silhouette
    with a crisp, well-defined outline for HOG to describe.
    """
    return hog(
        processed_image,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm='L2-Hys',
        feature_vector=True
    )


def create_model_sklearn(algorithm="rf", random_state=42):
    """
    Creates an UNTRAINED classifier for use by the training script only.
    NOTE: unlike a Keras model, this has no usable state until .fit() is
    called — calling .predict()/.predict_proba() on it raises
    sklearn.exceptions.NotFittedError. The live app should never
    instantiate one of these directly; it should load a trained bundle
    via load_model_sklearn() instead.
    """
    if algorithm == "svm":
        return SVC(
            kernel="rbf", probability=True,
            class_weight="balanced", random_state=random_state
        )
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced",
        random_state=random_state, n_jobs=-1
    )


def save_model_sklearn(bundle, save_path="asl_model_sklearn.pkl"):
    """bundle: dict with at least {'model': fitted_estimator, 'algorithm': str}."""
    with open(save_path, "wb") as f:
        pickle.dump(bundle, f)


def load_model_sklearn(load_path="asl_model_sklearn.pkl"):
    """
    Returns the bundle dict, or None (with an explanatory print) if no
    trained model exists yet. Deliberately does NOT fabricate a
    placeholder classifier — an untrained sklearn model can't predict at
    all, so pretending otherwise just delays the crash instead of
    preventing it. The app is expected to check for None.
    """
    if not os.path.exists(load_path):
        print(f"No trained model found at '{load_path}'.")
        print("Run train_model_sklearn.py first to create one.")
        return None

    with open(load_path, "rb") as f:
        return pickle.load(f)


def predict_with_sklearn(bundle, roi_bgr):
    """
    One-call convenience wrapper: raw ROI in, (label, confidence) out.
    Returns (None, 0.0) if there's no usable model.
    """
    if bundle is None or "model" not in bundle:
        return None, 0.0

    model = bundle["model"]

    processed = preprocess_image(roi_bgr)
    features = extract_features(processed).reshape(1, -1)

    probs = model.predict_proba(features)[0]
    best_idx = int(np.argmax(probs))
    confidence = float(probs[best_idx])

    # model.classes_ is authoritative: it's built directly from whatever
    # labels the model was actually fit on, in the exact order
    # predict_proba's columns come back in. There's no separate label
    # list to maintain, so no risk of a space/del-style ordering
    # mismatch — the label always matches what was trained by construction.
    label = model.classes_[best_idx]

    return label, confidence


"""
============================================================
EXAMPLE: wiring this into signspeak.py instead of the TF model
============================================================

from lightweight_alternative import load_model_sklearn, predict_with_sklearn

def load_model(self):
    self.model_bundle = load_model_sklearn("asl_model_sklearn.pkl")
    if self.model_bundle is None:
        self.update_status("No trained model — run train_model_sklearn.py first")
    else:
        algo = self.model_bundle.get("algorithm", "unknown")
        self.update_status(f"Loaded {algo} model successfully")

def process_frames(self):
    while self.is_running:
        if not self.frame_queue.empty():
            frame, roi = self.frame_queue.get()

            if self.model_bundle is not None:
                try:
                    label, confidence = predict_with_sklearn(self.model_bundle, roi)

                    if label is not None and confidence > self.confidence_threshold.get():
                        self.root.after(
                            0, lambda s=label, c=confidence: self.update_prediction(s, c)
                        )
                except Exception as e:
                    print("Prediction Error:", e)

        time.sleep(0.1)

Note the explicit "if self.model_bundle is not None" check — that's the
fix for bug #1 above. With no trained model yet, the app just sits idle
and reports its status instead of crashing on the first frame.
============================================================
"""