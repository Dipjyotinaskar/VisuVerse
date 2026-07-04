# model_trainer.py
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import argparse
import json
import time
import datetime
import platform
import numpy as np
import cv2
import tensorflow as tf

# NEW: force a non-interactive backend BEFORE importing pyplot.
# Without this, plt.show() can hang or throw on machines with no
# display / a broken Tk backend, which would kill training right
# after it finishes (after all the compute has already been spent).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ==========================================
# CLI ARGUMENTS (new — the old script accepted
# "python model_trainer.py path/to/dataset" but never
# actually read sys.argv, so the argument was silently ignored)
# ==========================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the ASL sign recognition model.",
        epilog=(
            "Example: python model_trainer.py dataset --epochs 30\n"
            "('dataset' above is a literal folder name in the current directory — "
            "replace it with your actual dataset path, e.g. the 'dataset' folder "
            "signspeak.py's Training Data Collector writes into.)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "dataset", nargs="?", default="dataset",
        help="Path to your dataset folder, e.g. 'dataset' (default: ./dataset)"
    )
    parser.add_argument("--img-size", type=int, default=64, help="Square image size (default: 64)")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size (default: 32)")
    parser.add_argument("--epochs", type=int, default=20, help="Max training epochs (default: 20)")
    parser.add_argument("--lr", type=float, default=0.001, help="Initial learning rate (default: 0.001)")
    parser.add_argument(
        "--model-out", default="asl_model.keras",
        help="Output path for the trained model (default: asl_model.keras — "
             "the modern format; avoid .h5, see fix_legacy_model.py for why)"
    )
    parser.add_argument("--label-map-out", default="label_map.json", help="Output path for the label map")
    parser.add_argument(
        "--resume-from", default=None,
        help="Path to an existing .keras/.h5 model to continue training instead of starting fresh"
    )
    parser.add_argument(
        "--no-augment", action="store_true",
        help="Disable data augmentation (useful for tiny/debug datasets)"
    )

    return parser.parse_args()

# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_path, img_size):

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    resized = cv2.resize(thresh, (img_size, img_size))

    normalized = resized / 255.0

    return normalized

# ==========================================
# LOAD DATASET
# ==========================================

def load_dataset(dataset_path, img_size):

    images = []
    labels = []

    label_map = {}

    class_names = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])

    if len(class_names) == 0:
        raise ValueError("\nNo class folders found inside dataset folder.")

    for idx, class_name in enumerate(class_names):
        label_map[class_name] = idx

    print("\nClasses Found:")
    print(label_map)

    # NEW: track per-class counts to warn about imbalance up front
    class_counts = {}

    for class_name in class_names:

        class_dir = os.path.join(dataset_path, class_name)

        image_files = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]

        class_counts[class_name] = len(image_files)

        print(f"\nLoading {class_name}: {len(image_files)} images")

        for file in image_files:

            try:
                image_path = os.path.join(class_dir, file)
                processed = preprocess_image(image_path, img_size)
                images.append(processed)
                labels.append(label_map[class_name])

            except Exception as e:
                print(f"Skipped {file} -> {e}")

    X = np.array(images, dtype=np.float32)
    y = np.array(labels)

    if len(X) == 0:
        raise ValueError("\nNo valid images found in dataset.")

    X = X.reshape(-1, img_size, img_size, 1)

    print(f"\nTotal Images Loaded: {len(X)}")

    # NEW: flag lopsided classes so a training-accuracy number
    # doesn't quietly hide a dataset that's 90% one letter
    counts = list(class_counts.values())
    if counts and max(counts) > 3 * max(1, min(counts)):
        print("\nWARNING: dataset is imbalanced across classes:")
        for cls, cnt in sorted(class_counts.items(), key=lambda x: x[1]):
            print(f"  {cls}: {cnt}")
        print("Class weighting will be applied during training to help offset this.\n")

    return X, y, label_map

# ==========================================
# CREATE MODEL
# ==========================================

def create_model(num_classes, img_size, lr):

    model = Sequential([

        tf.keras.Input(shape=(img_size, img_size, 1)),

        Conv2D(32, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Flatten(),

        Dense(256, activation='relu'),
        Dropout(0.5),

        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# ==========================================
# PLOT HISTORY
# ==========================================

def plot_history(history, out_path="training_history.png"):

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    print(f"Saved training curves: {out_path}")

# ==========================================
# NEW: CONFUSION MATRIX PLOT
# ==========================================

def plot_confusion_matrix(y_true, y_pred, class_names, out_path="confusion_matrix.png"):

    cm = confusion_matrix(y_true, y_pred)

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

# ==========================================
# MAIN
# ==========================================

def main():

    args = parse_args()

    print("\n===================================")
    print("SIGNOVATE MODEL TRAINER")
    print("===================================\n")

    print(f"TensorFlow version: {tf.__version__}")
    print(f"Keras version: {tf.keras.__version__}")

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"\nDataset folder not found:\n{args.dataset}")

    print(f"Dataset path: {os.path.abspath(args.dataset)}")

    # --------------------------------------
    # LOAD DATA
    # --------------------------------------

    print("\nLoading dataset...\n")

    X, y, label_map = load_dataset(args.dataset, args.img_size)

    total_images = len(X)

    print(f"\nTotal Images: {total_images}")

    # --------------------------------------
    # HANDLE VERY SMALL DATASET
    # --------------------------------------

    if total_images < 10:

        print("\nWARNING:")
        print("Dataset is extremely small.")
        print("Using all images for training.\n")

        X_train, y_train = X, y
        X_val, y_val = X, y
        X_test, y_test = X, y

    else:

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.10, random_state=42, stratify=y_train
        )

    print("\nDataset Split:")
    print(f"Training:   {len(X_train)}")
    print(f"Validation: {len(X_val)}")
    print(f"Testing:    {len(X_test)}")

    # --------------------------------------
    # NEW: CLASS WEIGHTS (offsets imbalance flagged during loading
    # instead of letting the majority class dominate the loss)
    # --------------------------------------

    unique_classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight='balanced', classes=unique_classes, y=y_train
    )
    class_weight_dict = dict(zip(unique_classes.tolist(), weights.tolist()))

    # --------------------------------------
    # DATA AUGMENTATION
    # --------------------------------------

    if args.no_augment:
        datagen = ImageDataGenerator()
    else:
        datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=False
        )

    datagen.fit(X_train)

    # --------------------------------------
    # CREATE OR RESUME MODEL
    # --------------------------------------

    num_classes = len(label_map)

    if args.resume_from and os.path.exists(args.resume_from):
        print(f"\nResuming training from: {args.resume_from}")
        try:
            model = tf.keras.models.load_model(args.resume_from)
        except Exception as e:
            print(f"\nCould not load --resume-from model ({type(e).__name__}: {e})")
            print("This usually means the file was saved under a different/older Keras version")
            print("(see fix_legacy_model.py if it's the BatchNormalization renorm error).")
            print("Starting a fresh model instead of resuming.\n")
            model = create_model(num_classes, args.img_size, args.lr)
    else:
        model = create_model(num_classes, args.img_size, args.lr)

    print("\nMODEL SUMMARY\n")
    model.summary()

    # --------------------------------------
    # CALLBACKS
    # --------------------------------------

    callbacks = [
        ModelCheckpoint(
            args.model_out, monitor='val_accuracy', save_best_only=True, verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=2, verbose=1
        ),
        # NEW: per-epoch metrics to a CSV so you have a permanent record
        # beyond whatever scrolls past in the terminal
        CSVLogger("training_log.csv", append=False),
    ]

    # --------------------------------------
    # TRAIN MODEL
    # --------------------------------------

    print("\n===================================")
    print("TRAINING STARTED")
    print("===================================\n")

    start_time = time.time()

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=args.batch_size),
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight_dict
    )

    elapsed = time.time() - start_time
    print(f"\nTraining took {elapsed/60:.1f} minutes")

    # --------------------------------------
    # EVALUATE MODEL
    # --------------------------------------

    print("\n===================================")
    print("EVALUATING MODEL")
    print("===================================\n")

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Loss: {test_loss:.4f}")

    # NEW: per-class precision/recall/F1 — overall accuracy alone hides
    # whether specific letters (commonly confusable ones like M/N/S/T)
    # are being learned at all
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    reverse_map = {v: k for k, v in label_map.items()}
    class_names = [reverse_map[i] for i in range(num_classes)]

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    plot_confusion_matrix(y_test, y_pred, class_names)

    # --------------------------------------
    # SAVE FINAL MODEL
    # --------------------------------------

    model.save(args.model_out)
    print(f"\nModel saved: {args.model_out}")

    # --------------------------------------
    # SAVE LABEL MAP
    # --------------------------------------

    with open(args.label_map_out, 'w') as f:
        json.dump(reverse_map, f, indent=4)

    print(f"Label map saved: {args.label_map_out}")

    # --------------------------------------
    # NEW: SAVE TRAINING METADATA
    # Lets signspeak.py compare the TF version a model was trained with
    # against whatever's currently installed, and warn proactively
    # instead of only surfacing a cryptic error at load time.
    # --------------------------------------

    meta = {
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
        "python_version": platform.python_version(),
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "test_accuracy": float(test_acc),
        "num_classes": num_classes,
        "total_images": total_images,
        "img_size": args.img_size,
    }

    with open("training_meta.json", "w") as f:
        json.dump(meta, f, indent=4)

    print("Training metadata saved: training_meta.json")

    # --------------------------------------
    # PLOT HISTORY
    # --------------------------------------

    plot_history(history)

    print("\n===================================")
    print("TRAINING COMPLETE")
    print("===================================\n")

# ==========================================
# RUN
# ==========================================

if __name__ == "__main__":
    main()