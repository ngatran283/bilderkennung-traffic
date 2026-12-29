"""
End-to-End Inference Pipeline for Traffic Sign Recognition.

This script orchestrates a two-stage process:
1. Detection: A fine-tuned YOLO model detects traffic signs in an image.
2. Classification: A custom-trained CNN classifies the cropped sign images.

The script loads both models, processes an input image, and produces an
annotated image with bounding boxes and the final classification labels.
"""

from pathlib import Path
import time
import onnx  # must be imported before torch/ultralytics to avoid ml_dtypes numpy-compat error
import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO
from tensorflow.keras.models import load_model

def load_models(detector_path, classifier_path):
    """
    Loads the YOLO detector and the CNN classifier models.

    Returns:
        A tuple containing the loaded detector and classifier models.
    """
    print("Loading models...")
    detector = None
    classifier = None
    try:
        detector = YOLO(detector_path)
        print(f"✅ YOLO Detector loaded successfully from: {detector_path}")
    except FileNotFoundError:
        print(f"❌ ERROR: YOLO detector weights not found at {detector_path}")
    except Exception as e:
        print(f"❌ An error occurred while loading the YOLO detector: {e}")

    try:
        classifier = load_model(classifier_path)
        print(f"✅ CNN Classifier loaded successfully from: {classifier_path}")
    except FileNotFoundError:
        print(f"❌ ERROR: Keras classifier model not found at {classifier_path}")
    except Exception as e:
        print(f"❌ An error occurred while loading the Keras classifier: {e}")

    if detector and classifier:
        print("--- All models loaded successfully. ---")

    return detector, classifier


def preprocess_for_classifier(image_crop, img_size=32):
    """
    Preprocesses a cropped image to match the input requirements of the CNN.

    Args:
        image_crop (np.array): A NumPy array representing the cropped sign image.
        img_size (int): The target square size for the image (e.g., 32 for a 32x32 image).

    Returns:
        The preprocessed image ready for the classifier, or None if input is invalid.
    """
    if image_crop is None or image_crop.size == 0:
        print("    ⚠️ Warning: Received an empty or invalid crop. Skipping preprocessing.")
        return None

    try:
        image_crop = cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if image_crop.shape[0] > image_crop.shape[1] else cv2.INTER_LINEAR
        resized_crop = cv2.resize(image_crop, (img_size, img_size), interpolation=interp)
        normalized_crop = resized_crop / 255.0
        reshaped_crop = normalized_crop.reshape(1, img_size, img_size, 3)
        return reshaped_crop
    except cv2.error as e:
        print(f"    ❌ ERROR during OpenCV operation in preprocessing: {e}")
        return None


def run_pipeline(img, detector, classifier, class_names):
    """
    Runs the full detection and classification pipeline on a single image.

    Steps:
        1. YOLOv8 detects all traffic signs (conf >= 0.5).
        2. All valid crops are preprocessed and batched together.
        3. A single CNN forward pass classifies all crops at once.
        4. Results are annotated onto the output image.

    If YOLO detects nothing, the entire image is classified as a fallback.

    Args:
        img (np.ndarray): Input image as a BGR numpy array.
        detector: Loaded YOLO model.
        classifier: Loaded Keras CNN model.
        class_names (dict): Mapping of class IDs to human-readable names.

    Returns:
        tuple: (annotated_image, findings)
            - annotated_image (np.ndarray): BGR image with bounding boxes and labels.
            - findings (list[dict]): Each dict has 'name' and 'confidence' keys.
    """
    if img is None:
        print("❌ ERROR: Received a None image.")
        return None, []
    t_start = time.perf_counter()
    print(f"--- Starting Pipeline on an image of shape: {img.shape} ---")
    output_image = img.copy()
    findings = []
    print("🔎 Step 1: Detecting signs with YOLOv8...")
    results = detector(img, verbose=False, conf=0.5)
    detected_boxes = results[0].boxes
    print(f"✅ Found {len(detected_boxes)} potential signs.")

    valid_boxes = []
    batch_crops = []

    h_img, w_img = img.shape[:2]
    for i, box in enumerate(detected_boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        print(f"\n  - Processing Detection #{i + 1}: ({x1}, {y1}, {x2}, {y2})")
        if not (y1 < y2 and x1 < x2):
            print("    Warning: Invalid bounding box, skipping.")
            continue
        pad_x = int((x2 - x1) * 0.15)
        pad_y = int((y2 - y1) * 0.15)
        cx1 = max(x1 - pad_x, 0)
        cy1 = max(y1 - pad_y, 0)
        cx2 = min(x2 + pad_x, w_img)
        cy2 = min(y2 + pad_y, h_img)
        preprocessed_crop = preprocess_for_classifier(img[cy1:cy2, cx1:cx2])
        if preprocessed_crop is not None:
            valid_boxes.append((x1, y1, x2, y2))
            batch_crops.append(preprocessed_crop[0])

    # Single CNN call for all crops at once
    if valid_boxes:
        print(f"Classifying {len(valid_boxes)} crop(s) in one batch...")
        all_probs = classifier.predict(np.stack(batch_crops, axis=0), verbose=0)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        for (x1, y1, x2, y2), probs in zip(valid_boxes, all_probs):
            final_class_id = int(np.argmax(probs))
            prediction_confidence = float(probs[final_class_id])
            uncertain = prediction_confidence < 0.8
            final_class_name = class_names.get(final_class_id, "Unknown")

            if uncertain:
                print(f"    ⚠️ Low CNN confidence ({prediction_confidence:.2%}), marking as unsicher.")
                label = f"unsicher? {final_class_name} {prediction_confidence:.1%}"
                box_color = (0, 165, 255)   # orange
                font_color = (0, 0, 0)
            else:
                findings.append({"name": final_class_name, "confidence": prediction_confidence})
                print(f"    '{final_class_name}' ({prediction_confidence:.2%})")
                label = f"{final_class_name} {prediction_confidence:.1%}"
                box_color = (0, 255, 0)     # green
                font_color = (0, 0, 0)

            (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            label_bg_y2 = y1 - baseline
            label_bg_y1 = max(label_bg_y2 - text_height - 10, 0)

            cv2.rectangle(output_image, (x1, y1), (x2, y2), box_color, thickness)
            cv2.rectangle(output_image, (x1, label_bg_y1), (x1 + text_width, label_bg_y2), box_color, cv2.FILLED)
            cv2.putText(output_image, label, (x1, y1 - 5), font, font_scale, font_color, 1)

    elapsed_ms = (time.perf_counter() - t_start) * 1000
    print(f"Pipeline finished in {elapsed_ms:.0f} ms.")

    # Overlay processing time (bottom-right corner)
    time_label = f"{elapsed_ms:.0f} ms"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(time_label, font, 0.8, 2)
    h_img, w_img = output_image.shape[:2]
    rx1 = w_img - tw - 11
    ry1 = h_img - th - bl - 11
    rx2 = w_img - 5
    ry2 = h_img - 5
    cv2.rectangle(output_image, (rx1, ry1), (rx2, ry2), (0, 0, 0), cv2.FILLED)
    cv2.putText(output_image, time_label, (rx1 + 3, ry2 - bl - 3), font, 0.8, (255, 255, 255), 2)

    cv2.destroyAllWindows()
    return output_image, findings
