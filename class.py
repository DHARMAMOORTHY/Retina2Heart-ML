# ============================================================
# HEART ATTACK RISK PREDICTION USING RETINAL FUNDUS IMAGES
# CAFPA + CNN-AFE + DS-HRCM
# ============================================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from collections import Counter
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from sklearn.metrics import classification_report, confusion_matrix

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "augmented_resized_V2"
IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 15
NUM_CLASSES = 5

# ============================================================
# 1️⃣ CAFPA – Contrast-Aware Fundus Preprocessing Algorithm
# ============================================================

def CAFPA_preprocessing(image):

    # Convert float image to uint8 if needed
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)

    # Convert RGB to LAB
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    # Apply CLAHE on L channel
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    l = clahe.apply(l)

    # Merge channels
    lab = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # Gaussian blur
    enhanced = cv2.GaussianBlur(enhanced, (3,3), 0)

    # Convert back to float32 normalized
    enhanced = enhanced.astype(np.float32) / 255.0

    return enhanced

# ============================================================
# 2️⃣ DATA GENERATORS
# ============================================================

train_datagen = ImageDataGenerator(
    preprocessing_function=CAFPA_preprocessing,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

val_test_datagen = ImageDataGenerator(
    preprocessing_function=CAFPA_preprocessing
)

train_generator = train_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = val_test_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, "val"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_generator = val_test_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, "test"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

def detect_class_imbalance(generator, dataset_name="augmented_resized_V2"):

    class_counts = Counter(generator.classes)
    total_samples = sum(class_counts.values())
    num_classes = len(class_counts)

    print(f"\n🔎 {dataset_name} Class Distribution:")
    print("--------------------------------------------------")

    for cls, count in sorted(class_counts.items()):
        percentage = (count / total_samples) * 100
        print(f"Class {cls} → {count} samples ({percentage:.2f}%)")

    print("--------------------------------------------------")
    print(f"Total Samples: {total_samples}")
    print(f"Number of Classes: {num_classes}")

    # Convert to numpy array
    counts_array = np.array(list(class_counts.values()))
    max_count = counts_array.max()
    min_count = counts_array.min()

    imbalance_ratio = max_count / min_count

    print(f"\nImbalance Ratio (Max/Min): {imbalance_ratio:.2f}")

    # Decision rule
    if imbalance_ratio > 1.5:
        print("⚠ Dataset is IMBALANCED")
        print("Recommendation: Use class_weight or Focal Loss.")
    else:
        print("✅ Dataset is BALANCED")

    # Plot class distribution
    plt.figure(figsize=(8,5))
    plt.bar(class_counts.keys(), class_counts.values())
    plt.xlabel("Class Label")
    plt.ylabel("Number of Samples")
    plt.title(f"{dataset_name} Class Distribution")
    plt.show()

    return class_counts


# ============================================================
# RUN DETECTION
# ============================================================

train_distribution = detect_class_imbalance(train_generator, "train")
val_distribution = detect_class_imbalance(val_generator, "val")
test_distribution = detect_class_imbalance(test_generator, "test")