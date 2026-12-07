# ==============================================================================
# Sunflower Disease Detection - Training Script (Final Corrected)
# ==============================================================================
#
# FIXES IN THIS VERSION:
#   - Uses sklearn train_test_split(stratify=...) for PROPER stratified split
#     (image_dataset_from_directory was splitting alphabetically, putting only
#      2 out of 4 classes in validation — giving fake 100% accuracy)
#   - MobileNetV2 base (lighter, faster than VGG16)
#   - Two-phase training: frozen base -> fine-tune with frozen BatchNorm
#   - tf.image augmentation (no Keras layer bugs)
#   - All evaluation uses the same val labels stored from the split
#
# ==============================================================================

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc


import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, BatchNormalization,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
)


# ==============================================================================
# CONFIGURATION
# ==============================================================================
DATASET_DIR   = r"D:\projects\sunflower ML\dataset"
SAVE_DIR      = r"D:\projects\sunflower ML\saved_models(1)\efficientnetb3"
IMG_SIZE      = 300
BATCH_SIZE    = 16
RANDOM_STATE  = 42

# Phase 1: Train only the head
PHASE1_EPOCHS = 30
PHASE1_LR     = 1e-3

# Phase 2: Fine-tune top layers
PHASE2_EPOCHS = 40
PHASE2_LR     = 1e-5

os.makedirs(SAVE_DIR, exist_ok=True)
tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ==============================================================================
# STEP 1: SCAN DATASET AND DO STRATIFIED SPLIT
# ==============================================================================
print("=" * 60)
print("Sunflower Disease Detection - Training (Final Corrected)")
print("=" * 60)
print(f"TensorFlow: {tf.__version__}")


def collect_file_paths(dataset_dir):
    """Scan dataset directory and return file paths, labels, class names."""
    class_names = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])
    file_paths, labels = [], []
    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(dataset_dir, cls)
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif")):
                file_paths.append(os.path.join(cls_dir, fname))
                labels.append(idx)
    return np.array(file_paths), np.array(labels, dtype=np.int32), class_names


all_paths, all_labels, CLASS_NAMES = collect_file_paths(DATASET_DIR)
NUM_CLASSES = len(CLASS_NAMES)

print(f"\nClasses ({NUM_CLASSES}): {CLASS_NAMES}")
print(f"Total images: {len(all_paths)}")
for i, name in enumerate(CLASS_NAMES):
    print(f"  {name}: {np.sum(all_labels == i)} images")

# STRATIFIED split: guarantees every class appears in both train and val
train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_paths, all_labels,
    test_size=0.2,
    stratify=all_labels,       # THIS IS THE KEY — ensures proportional classes
    random_state=RANDOM_STATE,
)

print(f"\nStratified Split:")
print(f"  Training:   {len(train_paths)} images")
print(f"  Validation: {len(val_paths)} images")
print(f"\n  Training class distribution:")
for i, name in enumerate(CLASS_NAMES):
    print(f"    {name}: {np.sum(train_labels == i)} images")
print(f"\n  Validation class distribution:")
for i, name in enumerate(CLASS_NAMES):
    print(f"    {name}: {np.sum(val_labels == i)} images")

# Save class names for prediction script
with open(os.path.join(SAVE_DIR, "class_names.json"), "w") as f:
    json.dump(CLASS_NAMES, f, indent=2)

# Class weights for imbalanced dataset
class_weights_array = compute_class_weight(
    "balanced", classes=np.unique(train_labels), y=train_labels
)
class_weight_dict = dict(enumerate(class_weights_array))
print("\nClass weights:")
for idx, w in class_weight_dict.items():
    print(f"  {CLASS_NAMES[idx]}: {w:.4f}")


# ==============================================================================
# STEP 2: DATA PIPELINE
# ==============================================================================
def load_and_preprocess(file_path, label):
    """Load image, resize, keep in [0, 255] for augmentation."""
    img_raw = tf.io.read_file(file_path)
    img = tf.image.decode_image(img_raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    return img, label


def augment(image, label):
    """Per-image augmentation on [0, 255] values."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=25.0)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = tf.image.random_saturation(image, 0.8, 1.2)
    k = tf.random.uniform([], 0, 4, dtype=tf.int32)
    image = tf.image.rot90(image, k=k)
    image = tf.clip_by_value(image, 0.0, 255.0)
    return image, label


def apply_mobilenet_preprocessing(image, label):
    """MobileNetV2 preprocessing: scales pixels to [-1, 1]."""
    return preprocess_input(image), label


def build_dataset(file_paths, file_labels, is_training=True):
    """Build tf.data pipeline."""
    ds = tf.data.Dataset.from_tensor_slices((file_paths, file_labels))

    if is_training:
        ds = ds.shuffle(len(file_paths), reshuffle_each_iteration=True)

    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)

    if is_training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.map(apply_mobilenet_preprocessing, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


train_ds = build_dataset(train_paths, train_labels, is_training=True)
val_ds   = build_dataset(val_paths,   val_labels,   is_training=False)


# ==============================================================================
# STEP 3: BUILD MODEL
# ==============================================================================
base_model = EfficientNetB3(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)


# ==============================================================================
# PHASE 1: TRAIN THE HEAD (base frozen)
# ==============================================================================
print(f"\n{'='*60}")
print("PHASE 1: Training classification head (base frozen)")
print(f"{'='*60}")

model.compile(
    optimizer=Adam(learning_rate=PHASE1_LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

trainable_params = sum(
    tf.keras.backend.count_params(w) for w in model.trainable_weights
)
print(f"Total params: {model.count_params():,}")
print(f"Trainable params: {trainable_params:,}")

callbacks_p1 = [
    EarlyStopping(
        monitor="val_loss", patience=8,
        restore_best_weights=True, verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss", factor=0.5,
        patience=3, min_lr=1e-6, verbose=1,
    ),
]

history_p1 = model.fit(
    train_ds, validation_data=val_ds,
    epochs=PHASE1_EPOCHS,
    callbacks=callbacks_p1,
    class_weight=class_weight_dict,
    verbose=1,
)

p1_loss, p1_acc = model.evaluate(val_ds, verbose=0)
print(f"\nPhase 1 Result: Val Accuracy = {p1_acc:.4f}, Val Loss = {p1_loss:.4f}")

# Save Phase 1 model
model.save(os.path.join(SAVE_DIR, "phase1_model.keras"))
print("Phase 1 model saved.")


# ==============================================================================
# PHASE 2: FINE-TUNE TOP LAYERS
# ==============================================================================
print(f"\n{'='*60}")
print("PHASE 2: Fine-tuning top layers (slow learning rate)")
print(f"{'='*60}")

FINE_TUNE_AT = 100
base_model.trainable = True

# Freeze early layers
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False

# CRITICAL: Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

trainable_count = sum(1 for l in base_model.layers if l.trainable)
frozen_bn = sum(1 for l in base_model.layers
                if isinstance(l, tf.keras.layers.BatchNormalization))
print(f"Unfroze {trainable_count} layers, kept {frozen_bn} BatchNorm layers frozen")

model.compile(
    optimizer=Adam(learning_rate=PHASE2_LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_p2 = [
    EarlyStopping(
        monitor="val_loss", patience=10,
        restore_best_weights=True, verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss", factor=0.5,
        patience=4, min_lr=1e-7, verbose=1,
    ),
    ModelCheckpoint(
        filepath=os.path.join(SAVE_DIR, "best_model.keras"),
        monitor="val_accuracy", save_best_only=True, verbose=1,
    ),
]

history_p2 = model.fit(
    train_ds, validation_data=val_ds,
    epochs=PHASE2_EPOCHS,
    callbacks=callbacks_p2,
    class_weight=class_weight_dict,
    verbose=1,
)

model.save(os.path.join(SAVE_DIR, "final_model.keras"))


# ==============================================================================
# STEP 5: EVALUATION (using the stored val_labels — no re-splitting)
# ==============================================================================
print(f"\n{'='*60}")
print("FINAL EVALUATION")
print(f"{'='*60}")

# GENERATE PREDICTIONS AND PROBABILITIES
val_preds_probs = []
val_labels_list = []
for images, labels in val_ds:
    probs = model.predict(images, verbose=0)
    val_preds_probs.extend(probs)
    val_labels_list.extend(labels.numpy())

val_preds_probs = np.array(val_preds_probs)
val_labels_array = np.array(val_labels_list)
val_preds_all = np.argmax(val_preds_probs, axis=1)

# Verify all classes are present
print(f"\nEvaluated {len(val_labels)} validation images")
print(f"True label classes: {np.unique(val_labels)}")
print(f"Predicted classes:  {np.unique(val_preds_all)}")
for i, name in enumerate(CLASS_NAMES):
    true_count = np.sum(val_labels == i)
    pred_count = np.sum(val_preds_all == i)
    print(f"  {name}: {true_count} true, {pred_count} predicted")

print("\nClassification Report:")
print(classification_report(
    val_labels, val_preds_all,
    target_names=CLASS_NAMES,
    labels=list(range(NUM_CLASSES)),
    zero_division=0,
))

final_acc = np.mean(val_labels == val_preds_all)
print(f"Final Validation Accuracy: {final_acc:.4f} ({final_acc*100:.1f}%)")

# ── Confusion Matrix ──
cm = confusion_matrix(val_labels, val_preds_all, labels=list(range(NUM_CLASSES)))
plt.figure(figsize=(8, 7))
plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
plt.title("Confusion Matrix", fontsize=14)
plt.colorbar()
tick_marks = np.arange(NUM_CLASSES)
plt.xticks(tick_marks, CLASS_NAMES, rotation=45, ha="right", fontsize=10)
plt.yticks(tick_marks, CLASS_NAMES, fontsize=10)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", fontsize=14,
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

# EXPORT CONFUSION MATRIX DATA
cm_df = pd.DataFrame(cm, index=[f"True_{c}" for c in CLASS_NAMES], columns=[f"Pred_{c}" for c in CLASS_NAMES])
cm_df.to_csv(os.path.join(SAVE_DIR, "confusion_matrix_data.csv"))

# EXPORT ROC DATA & PLOT ROC CURVES
y_true_bin = label_binarize(val_labels_array, classes=list(range(NUM_CLASSES)))
roc_data_list = []
plt.figure(figsize=(10, 8))
for i in range(NUM_CLASSES):
    fpr, tpr, thresholds = roc_curve(y_true_bin[:, i], val_preds_probs[:, i])
    roc_auc = auc(fpr, tpr)
    for f, t, th in zip(fpr, tpr, thresholds):
        roc_data_list.append({"Class": CLASS_NAMES[i], "FPR": f, "TPR": t, "Threshold": th, "AUC": roc_auc})
    plt.plot(fpr, tpr, lw=2, label=f'{CLASS_NAMES[i]} (AUC = {roc_auc:0.4f})')

roc_df = pd.DataFrame(roc_data_list)
roc_df.to_csv(os.path.join(SAVE_DIR, "roc_curve_data.csv"), index=False)

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "roc_final.png"), dpi=150)
plt.close()

# ── Learning Curves ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

all_acc = history_p1.history["accuracy"] + history_p2.history["accuracy"]
all_val_acc = history_p1.history["val_accuracy"] + history_p2.history["val_accuracy"]
all_loss = history_p1.history["loss"] + history_p2.history["loss"]
all_val_loss = history_p1.history["val_loss"] + history_p2.history["val_loss"]
phase1_end = len(history_p1.history["accuracy"])

axes[0].plot(all_acc, label="Train Accuracy")
axes[0].plot(all_val_acc, label="Val Accuracy")
axes[0].axvline(x=phase1_end, color="red", linestyle="--", alpha=0.5,
                label="Phase 2 starts")
axes[0].set_title("Accuracy", fontsize=13)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].set_ylim(0, 1)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(all_loss, label="Train Loss")
axes[1].plot(all_val_loss, label="Val Loss")
axes[1].axvline(x=phase1_end, color="red", linestyle="--", alpha=0.5,
                label="Phase 2 starts")
axes[1].set_title("Loss", fontsize=13)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle("Training Progress (Phase 1: Head Only -> Phase 2: Fine-Tune)",
             fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "learning_curves.png"), dpi=150)
plt.close()

# EXPORT LEARNING CURVES DATA
if 'history_p1' in locals() and 'history_p2' in locals():
    history_df = pd.DataFrame()
    for key in history_p1.history.keys():
        history_df[key] = history_p1.history[key] + history_p2.history[key]
    history_df.to_csv(os.path.join(SAVE_DIR, "learning_curves_data.csv"), index=False)
else:
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(os.path.join(SAVE_DIR, "learning_curves_data.csv"), index=False)

print(f"\nModels saved to: {SAVE_DIR}")
print(f"  best_model.keras   (highest val_accuracy from Phase 2)")
print(f"  phase1_model.keras (Phase 1 model)")
print(f"  final_model.keras  (last epoch)")
print(f"\nTraining complete!")
