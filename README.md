# Sunflower disease training scripts

This repository contains the five model training scripts for the sunflower leaf disease classification project:

- `train_alexnet.py`
- `train_efficientnetb3.py`
- `train_inceptionv3.py`
- `train_mobilenetv2.py`
- `train_vgg.py`

The scripts expect the dataset under `D:\projects\sunflower ML\dataset`, organized into one folder per class. They currently use fixed Windows paths; update `DATASET_DIR` and `SAVE_DIR` in a script if your folders differ.

Each script trains one model and writes its checkpoints, evaluation plots, and CSV outputs to its configured `saved_models(1)` subfolder. AlexNet is trained from scratch; the other four scripts use two-phase transfer learning.

The scripts require Python packages including TensorFlow, NumPy, pandas, scikit-learn, and Matplotlib. Install compatible versions for your Python and hardware environment before running a script.
