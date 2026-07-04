# train_model.py
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =========================
# SETTINGS
# =========================

DATASET_PATH = "dataset"

IMG_SIZE = 64
BATCH_SIZE = 8
EPOCHS = 15

MODEL_SAVE_PATH = "asl_model.h5"

# =========================
# CHECK DATASET
# =========================

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

# =========================
# IMAGE GENERATOR
# =========================

datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

# =========================
# TRAIN DATA
# =========================

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    shuffle=True
)

# =========================
# SHOW CLASSES
# =========================

print("\nClasses Found:")
print(train_data.class_indices)

# =========================
# MODEL
# =========================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(64, 64, 1)),

    tf.keras.layers.Conv2D(
        32,
        (3,3),
        activation='relu'
    ),

    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(
        64,
        (3,3),
        activation='relu'
    ),

    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(
        128,
        (3,3),
        activation='relu'
    ),

    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation='relu'
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        train_data.num_classes,
        activation='softmax'
    )
])

# =========================
# COMPILE
# =========================

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# =========================
# SUMMARY
# =========================

model.summary()

# =========================
# TRAIN
# =========================

print("\nTraining started...\n")

history = model.fit(
    train_data,
    epochs=EPOCHS
)

# =========================
# SAVE MODEL
# =========================

model.save(MODEL_SAVE_PATH)

print("\nMODEL SAVED SUCCESSFULLY")
print(f"Saved to: {MODEL_SAVE_PATH}")