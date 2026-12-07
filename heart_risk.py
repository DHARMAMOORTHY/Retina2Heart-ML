# %%
# ============================================================

# HEART ATTACK RISK PREDICTION – CPU OPTIMIZED VERSION
# MobileNetV2 + CAFPA + Class Weights
# ============================================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ============================================================
# CONFIGURATION (CPU FRIENDLY)
# ============================================================

DATASET_PATH = "augmented_resized_V2"
IMG_SIZE = 160          # Reduced from 224 → Faster CPU training
BATCH_SIZE = 32         # Smaller batch for CPU
EPOCHS = 20
NUM_CLASSES = 5

print("\nTensorFlow Version:", tf.__version__)
print("Available GPU:", tf.config.list_physical_devices('GPU'))

# ============================================================
# 1️⃣ CAFPA PREPROCESSING
# ============================================================

def CAFPA_preprocessing(image):

    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    enhanced = cv2.GaussianBlur(enhanced, (3,3), 0)
    enhanced = enhanced.astype(np.float32) / 255.0

    return enhanced

# ============================================================
# 2️⃣ DATA GENERATORS (Light Augmentation)
# ============================================================

train_datagen = ImageDataGenerator(
    preprocessing_function=CAFPA_preprocessing,
    rotation_range=8,
    zoom_range=0.08,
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

# ============================================================
# 3️⃣ CLASS WEIGHTS (Important for Imbalance)
# ============================================================

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)

class_weights = dict(enumerate(class_weights))
print("\nClass Weights:", class_weights)

# ============================================================
# 4️⃣ MODEL – MobileNetV2 (CPU Efficient)
# ============================================================

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Stage 1: Freeze backbone (faster convergence on CPU)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# ============================================================
# 5️⃣ COMPILE
# ============================================================

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

model.summary()

# ============================================================
# 6️⃣ CALLBACKS
# ============================================================

callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True),
    ReduceLROnPlateau(patience=3, factor=0.3, verbose=1),
    ModelCheckpoint("best_cpu_mobilenet_model.keras", save_best_only=True)
]

# ============================================================
# 7️⃣ TRAIN (WITH CLASS WEIGHTS)
# ============================================================

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights
)

# ============================================================
# 8️⃣ EVALUATION
# ============================================================

test_loss, test_acc, test_auc = model.evaluate(test_generator)
print("\nTest Accuracy:", test_acc)
print("Test AUC:", test_auc)

# ============================================================
# 9️⃣ CONFUSION MATRIX
# ============================================================

predictions = model.predict(test_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ============================================================
# SAVE MODEL
# ============================================================

model.save("Heart_Attack_Risk_CPU_Optimized_MobileNet.keras")
print("\nCPU Optimized Model Saved Successfully!")