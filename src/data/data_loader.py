from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

def _to_object_array(images):
    arr = np.empty(len(images), dtype=object)
    for i, img in enumerate(images):
        arr[i] = img
    return arr

def preprocess_images(images, meta, img_size=32, use_roi=False, grayscale=True):
    processed = []
    for img, (_, row) in zip(images, meta.iterrows()):
        if use_roi:
            img = img[row["Roi.Y1"]:row["Roi.Y2"], row["Roi.X1"]:row["Roi.X2"]]
        if grayscale:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        interp = cv2.INTER_AREA if img.shape[0] > img.shape[1] else cv2.INTER_LINEAR
        img = cv2.resize(img, (img_size, img_size),interpolation=interp)
        processed.append(img)

    X = np.array(processed, dtype=np.float32) / 255.0   # (N, 32, 32)
    if grayscale:
        X = np.expand_dims(X, axis=-1)               # (N, 32, 32, 1)
    return X

def _load_split(data_dir, csv_path):
    """Loads images, labels and metadata of one split based on its CSV file."""
    df = pd.read_csv(csv_path)
    images, labels, valid_rows = [], [], []
    n_failed = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Loading {csv_path.name}"):
        img = cv2.imread(str(data_dir / row["Path"]))
        if img is None:
            n_failed += 1
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)
        labels.append(row["ClassId"])
        valid_rows.append(idx)

    if n_failed:
        print(f"⚠️ {n_failed} images from {csv_path.name} could not be loaded.")
    meta = df.loc[valid_rows].reset_index(drop=True)
    return _to_object_array(images), np.array(labels), meta


def load_gtsrb_data(data_dir):
    """
    Loads the GTSRB dataset using meta/Train.csv and meta/Test.csv.

    Args:
        data_dir (str or Path): Path to the 'processed' directory.
    Returns:
        tuple: (X_train, y_train, X_test, y_test)
    """
    data_dir = Path(data_dir)
    meta_dir = data_dir / "meta"
    # 1. Load
    X_train, y_train, meta_train = _load_split(data_dir, meta_dir / "Train.csv")
    X_test,  y_test,  meta_test  = _load_split(data_dir, meta_dir / "Test.csv")
    # 2. Preprocessing (grayscale, resize 32×32, normalize 0–1, add channel dimension)
    X_train = preprocess_images(X_train, meta_train, use_roi=False,grayscale=False)
    X_test  = preprocess_images(X_test,  meta_test,  use_roi=False,grayscale=False)
    print("✅ Data loading, resizing.")
    print(f"Training images shape: {X_train.shape}, Labels shape: {y_train.shape}")
    print(f"Test images shape: {X_test.shape}, Labels shape: {y_test.shape}")
    return X_train, y_train, meta_train, X_test, y_test,meta_test