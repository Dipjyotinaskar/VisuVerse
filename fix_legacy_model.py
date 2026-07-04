# fix_legacy_model.py
"""
One-time repair utility for asl_model.h5 files that fail to load with:

    TypeError: Unrecognized keyword arguments passed to BatchNormalization:
    {'renorm': False, 'renorm_clipping': None, 'renorm_momentum': 0.99}

WHY THIS HAPPENS:
Keras always serializes a layer's FULL parameter set, including defaults
you never touched. Older Keras (2.x, the "tf.keras" most tutorials use)
BatchNormalization has renorm / renorm_clipping / renorm_momentum
options, so any model with a BatchNormalization layer gets those keys
baked into its saved config — whether or not you ever used batch
renormalization. Keras 3 (bundled with modern TensorFlow) rewrote
BatchNormalization and dropped support for those arguments entirely, so
loading an old file under a new Keras version fails at the exact moment
it tries to reconstruct that one layer.

Nothing about your trained WEIGHTS is affected — this is purely a
saved-config compatibility issue for one layer type.

WHAT THIS SCRIPT DOES:
  1. Reads the raw architecture JSON directly out of the .h5 file with
     h5py (bypassing Keras's own loader entirely, so the incompatible
     keys never reach a Keras constructor)
  2. Strips the renorm* keys from every BatchNormalization layer it
     finds, anywhere in the architecture
  3. Rebuilds the model from the patched architecture
  4. Loads your ORIGINAL weights into it
  5. Re-compiles it (so it's usable both for signspeak.py's predictions
     AND for --resume-from in model_trainer.py) and saves the result in
     the modern .keras format

USAGE:
    python fix_legacy_model.py asl_model.h5
    python fix_legacy_model.py asl_model.h5 --out asl_model.keras
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import argparse
import json
import h5py
import tensorflow as tf


RENORM_KEYS = ("renorm", "renorm_clipping", "renorm_momentum")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Repair a legacy .h5 model broken by the Keras 3 BatchNormalization change."
    )
    parser.add_argument("model_path", help="Path to the broken .h5 model")
    parser.add_argument(
        "--out", default=None,
        help="Output path (default: same name with a .keras extension)"
    )
    return parser.parse_args()


def strip_renorm_keys(node):
    """Recursively walks a model config (dicts/lists) and strips
    renorm* keys from any BatchNormalization layer's config, however
    deeply it's nested (Sequential, Functional, nested submodels)."""

    if isinstance(node, dict):

        if node.get("class_name") == "BatchNormalization":
            cfg = node.get("config", {})
            for key in RENORM_KEYS:
                cfg.pop(key, None)

        for value in node.values():
            strip_renorm_keys(value)

    elif isinstance(node, list):
        for item in node:
            strip_renorm_keys(item)


def main():

    args = parse_args()

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")

    out_path = args.out or os.path.splitext(args.model_path)[0] + ".keras"

    print(f"TensorFlow version: {tf.__version__}")
    print(f"Keras version: {tf.keras.__version__}")

    print(f"\nReading architecture from: {args.model_path}")

    with h5py.File(args.model_path, "r") as f:
        raw_config = f.attrs.get("model_config")

        if raw_config is None:
            raise ValueError(
                "Could not find 'model_config' in this .h5 file — it may not be "
                "a Keras full-model file (e.g. it could be weights-only), or may "
                "be in a format this script doesn't handle."
            )

        if isinstance(raw_config, bytes):
            raw_config = raw_config.decode("utf-8")

    config_dict = json.loads(raw_config)

    print("Patching BatchNormalization layers (stripping renorm* keys)...")
    strip_renorm_keys(config_dict)

    patched_json = json.dumps(config_dict)

    print("Rebuilding model from patched architecture...")
    model = tf.keras.models.model_from_json(patched_json)

    print("Loading original weights into the rebuilt architecture...")
    model.load_weights(args.model_path)

    # Re-compile so the repaired file works both for inference
    # (signspeak.py) and as a --resume-from starting point
    # (model_trainer.py) without extra steps.
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.save(out_path)

    print(f"\nRepaired model saved to: {out_path}")
    print("Your training and weights are untouched — only the saved layer-config")
    print("format was patched so it loads under this Keras version.")
    print(f"\nPoint signspeak.py at this by making sure '{out_path}' is named")
    print("asl_model.keras (or update the candidates list in load_model()).")


if __name__ == "__main__":
    main()