# train_model_sklearn.py
"""
Trains the scikit-learn (TensorFlow-free) fallback model for SignSpeak.
Companion to lightweight_alternative.py — run this first to produce
asl_model_sklearn.pkl before the app can make predictions.

Usage:
    python train_model_sklearn.py
    python train_model_sklearn.py dataset
    python train_model_sklearn.py dataset --skip-svm --val-split 0.25
"""

import os
import time
import json
import argparse
import numpy as np
import cv2

import matplotlib
matplotlib.use("Agg")  # save-only backend; avoids GUI/display crashes
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from lightweight_alternative import (
    CAPTURE_SIZE, IMG_SIZE,
    HOG_ORIENTATIONS, HOG_PIXELS_PER_CELL, HOG_CELLS_PER_BLOCK,
    preprocess_image, extract_features,
    create_model_sklearn, save_model_sklearn
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the scikit-learn ASL fallback model.")
    parser.add_argument("dataset", nargs="?", default="dataset", help="Path to dataset folder (default: ./dataset)")
    parser.add_argument("--model-out", default="asl_model_sklearn.pkl")
    parser.add_argument("--label-map-out", default="label_map_sklearn.json")
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-svm", action="store_true",
        help="Only train Random Forest. SVM (probability=True) trains slower "
             "and its internal calibration needs several samples per class."
    )
    return parser.parse_args()


def load_dataset(dataset_path):

    features = []
    labels = []

    class_names = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])

    if not class_names:
        raise ValueError(f"No class folders found inside '{dataset_path}'.")

    print("\nClasses found:", class_names)

    class_counts = {}

    for class_name in class_names:

        class_dir = os.path.join(dataset_path, class_name)
        image_files = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        class_counts[class_name] = len(image_files)

        print(f"Loading {class_name}: {len(image_files)} images")

        for file in image_files:

            path = os.path.join(class_dir, file)
            img = cv2.imread(path)

            if img is None:
                print(f"  Skipped unreadable file: {file}")
                continue

            processed = preprocess_image(img)
            feat = extract_features(processed)

            features.append(feat)
            labels.append(class_name)  # kept as STRING labels — see lightweight_alternative.py

    X = np.array(features, dtype=np.float32)
    y = np.array(labels)

    if len(X) == 0:
        raise ValueError("No valid images found in dataset.")

    print(f"\nTotal images loaded: {len(X)}")
    print(f"HOG feature vector length: {X.shape[1]}")

    counts = list(class_counts.values())
    if counts and max(counts) > 3 * max(1, min(counts)):
        print("\nWARNING: dataset is imbalanced across classes:")
        for cls, cnt in sorted(class_counts.items(), key=lambda x: x[1]):
            print(f"  {cls}: {cnt}")
        print("class_weight='balanced' will help offset this, but more even capture counts help more.\n")

    return X, y, class_names


def plot_confusion(y_true, y_pred, class_names, out_path):

    cm = confusion_matrix(y_true, y_pred, labels=class_names)

    fig, ax = plt.subplots(figsize=(max(8, len(class_names) * 0.4), max(8, len(class_names) * 0.4)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Saved confusion matrix: {out_path}")


def main():

    args = parse_args()

    print("\n===================================")
    print("SIGNSPEAK SCIKIT-LEARN TRAINER")
    print("===================================\n")

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Dataset folder not found: {args.dataset}")

    print(f"Dataset path: {os.path.abspath(args.dataset)}")

    X, y, class_names = load_dataset(args.dataset)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.val_split, random_state=args.seed, stratify=y
    )

    print(f"\nTraining: {len(X_train)}  |  Testing: {len(X_test)}")

    # --------------------------------------
    # TRAIN + COMPARE CANDIDATES
    # --------------------------------------

    candidates = {"rf": create_model_sklearn("rf", args.seed)}
    if not args.skip_svm:
        candidates["svm"] = create_model_sklearn("svm", args.seed)

    results = {}

    for name, model in candidates.items():

        print(f"\nTraining {name}...")

        try:
            start = time.time()
            model.fit(X_train, y_train)
            elapsed = time.time() - start

            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)

            print(f"{name} test accuracy: {acc:.4f}  ({elapsed:.1f}s)")

            results[name] = {"model": model, "accuracy": acc, "preds": preds}

        except Exception as e:
            print(f"{name} training failed: {e}")

    if not results:
        raise RuntimeError("All candidate models failed to train.")

    # --------------------------------------
    # PICK THE BEST
    # --------------------------------------

    best_name = max(results, key=lambda n: results[n]["accuracy"])
    best = results[best_name]

    print(f"\nBest model: {best_name}  (test accuracy: {best['accuracy']:.4f})")

    print("\nClassification Report (best model):\n")
    print(classification_report(y_test, best["preds"], zero_division=0))

    plot_confusion(y_test, best["preds"], class_names, "confusion_matrix_sklearn.png")

    # --------------------------------------
    # SAVE MODEL BUNDLE
    # --------------------------------------

    bundle = {
        "model": best["model"],
        "algorithm": best_name,
        "capture_size": CAPTURE_SIZE,
        "img_size": IMG_SIZE,
        "hog_orientations": HOG_ORIENTATIONS,
        "hog_pixels_per_cell": HOG_PIXELS_PER_CELL,
        "hog_cells_per_block": HOG_CELLS_PER_BLOCK,
    }

    save_model_sklearn(bundle, args.model_out)
    print(f"\nModel saved: {args.model_out}")

    # Human-readable reference only — the model itself is self-describing
    # via .classes_, so the app doesn't actually need this file to work.
    label_map = {i: c for i, c in enumerate(best["model"].classes_.tolist())}
    with open(args.label_map_out, "w") as f:
        json.dump(label_map, f, indent=4)
    print(f"Label reference saved: {args.label_map_out}")

    print("\n===================================")
    print("TRAINING COMPLETE")
    print("===================================\n")


if __name__ == "__main__":
    main()