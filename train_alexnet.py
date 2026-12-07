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
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

DATASET_DIR   = r"D:\projects\sunflower ML\dataset"
SAVE_DIR      = r"D:\projects\sunflower ML\saved_models(1)\alexnet"
IMG_SIZE      = 227
BATCH_SIZE    = 16
RANDOM_STATE  = 42
EPOCHS        = 60
LR            = 1e-4

os.makedirs(SAVE_DIR, exist_ok=True)
tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

def collect_file_paths(dataset_dir):
    class_names = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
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

train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_paths, all_labels, test_size=0.2, stratify=all_labels, random_state=RANDOM_STATE
)

with open(os.path.join(SAVE_DIR, "class_names.json"), "w") as f:
    json.dump(CLASS_NAMES, f, indent=2)

class_weights_array = compute_class_weight("balanced", classes=np.unique(train_labels), y=train_labels)
class_weight_dict = dict(enumerate(class_weights_array))

def load_and_preprocess(file_path, label):
    img_raw = tf.io.read_file(file_path)
    img = tf.image.decode_image(img_raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    return img, label

def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=25.0)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = tf.image.random_saturation(image, 0.8, 1.2)
    k = tf.random.uniform([], 0, 4, dtype=tf.int32)
    image = tf.image.rot90(image, k=k)
    image = tf.clip_by_value(image, 0.0, 255.0)
    return image, label

def apply_preprocessing(image, label):
    image = (image / 127.5) - 1.0 # normalize to [-1, 1]
    return image, label

def build_dataset(file_paths, file_labels, is_training=True):
    ds = tf.data.Dataset.from_tensor_slices((file_paths, file_labels))
    if is_training:
        ds = ds.shuffle(len(file_paths), reshuffle_each_iteration=True)
    # Use a fixed number of parallel calls to avoid OOM with large images
    ds = ds.map(load_and_preprocess, num_parallel_calls=4)
    if is_training:
        ds = ds.map(augment, num_parallel_calls=4)
    ds = ds.map(apply_preprocessing, num_parallel_calls=4)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = build_dataset(train_paths, train_labels, is_training=True)
val_ds   = build_dataset(val_paths,   val_labels,   is_training=False)

def build_alexnet(input_shape, num_classes):
    model = Sequential([
        Conv2D(96, (11,11), strides=(4,4), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(pool_size=(3,3), strides=(2,2)),
        Conv2D(256, (5,5), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(3,3), strides=(2,2)),
        Conv2D(384, (3,3), padding='same', activation='relu'),
        Conv2D(384, (3,3), padding='same', activation='relu'),
        Conv2D(256, (3,3), padding='same', activation='relu'),
        MaxPooling2D(pool_size=(3,3), strides=(2,2)),
        Flatten(),
        Dense(1024, activation='relu'),
        Dropout(0.5),
        Dense(1024, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    return model

model = build_alexnet((IMG_SIZE, IMG_SIZE, 3), NUM_CLASSES)
model.compile(optimizer=Adam(learning_rate=LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

callbacks = [
    EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7, verbose=1),
    ModelCheckpoint(filepath=os.path.join(SAVE_DIR, "best_model.keras"), monitor="val_accuracy", save_best_only=True, verbose=1)
]

print("Training AlexNet model...")
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, class_weight=class_weight_dict, verbose=1)

model.save(os.path.join(SAVE_DIR, "final_model.keras"))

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

print("\nClassification Report:")
print(classification_report(val_labels, val_preds_all, target_names=CLASS_NAMES, labels=list(range(NUM_CLASSES)), zero_division=0))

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
        plt.text(j, i, str(cm[i, j]), ha="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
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

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history.history["accuracy"], label="Train Accuracy")
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
axes[0].set_title("Accuracy")
axes[0].legend()
axes[1].plot(history.history["loss"], label="Train Loss")
axes[1].plot(history.history["val_loss"], label="Val Loss")
axes[1].set_title("Loss")
axes[1].legend()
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

print(f"\nModels and plots saved to: {SAVE_DIR}")
