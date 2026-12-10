"""
Real-time Traffic Sign Detection and Recognition.

This script uses the end-to-end pipeline to process a live video stream
from a webcam or a video file. It performs the following steps in a loop:
1. Reads a frame from the video source.
2. Passes the frame to the processing pipeline (detector + classifier).
3. Displays the annotated frame in a window.
"""

from pathlib import Path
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
        interp = cv2.INTER_AREA if image_crop.shape[0] > image_crop.shape[1] else cv2.INTER_LINEAR
        resized_crop = cv2.resize(image_crop, (img_size, img_size), interpolation=interp)
        normalized_crop = resized_crop / 255.0
        reshaped_crop = normalized_crop.reshape(1, img_size, img_size, 3)
        return reshaped_crop
    except cv2.error as e:
        print(f"    ❌ ERROR during OpenCV operation in preprocessing: {e}")
        return None


def process_frame(frame, detector, classifier, class_names):
    """
    This function takes a single video frame and runs the full pipeline.
    It detects signs, classifies them, and returns an annotated frame.

    Args:
        frame (np.array): The video frame to process.
        detector: The loaded YOLO model.
        classifier: The loaded Keras CNN model.
        class_names (dict): A dictionary mapping class IDs to names.

    Returns:
        The annotated frame as a NumPy array.
    """
    output_frame = frame.copy()

    # 1. --- Detection Stage ---
    results = detector(frame, verbose=False)
    detected_boxes = results[0].boxes

    # 2. --- Loop Through Detections ---
    for box in detected_boxes:
        # Extract coordinates for the bounding box.
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # --- Cropping and Classification Stage ---
        # Ensure the bounding box has a valid, non-zero area.
        if y1 < y2 and x1 < x2:
            # Crop the detected sign from the original, clean frame.
            sign_crop = frame[y1:y2, x1:x2]

            # Preprocess the crop to match the CNN's input requirements.
            preprocessed_crop = preprocess_for_classifier(sign_crop)

            # Initialize a default name in case classification fails.
            final_class_name = "Processing..."
            prediction_confidence = 0

            # If the crop was preprocessed successfully, classify it.
            if preprocessed_crop is not None:
                probabilities = classifier.predict(preprocessed_crop, verbose=0)
                final_class_id = np.argmax(probabilities)
                prediction_confidence = probabilities[0, final_class_id]

                # Look up the human-readable name for the predicted ID.
                final_class_name = class_names.get(final_class_id, "Unknown")

            # 3. --- Annotation Stage ---
            label = f"{final_class_name} {prediction_confidence:.0%}"
            box_color = (0, 255, 0)  # Green
            font_color = (255, 255, 255)  # White
            font = cv2.FONT_HERSHEY_SIMPLEX

            cv2.rectangle(output_frame, (x1, y1), (x2, y2), box_color, 2)

            # Create a filled background for the text label for better readability.
            (text_width, text_height), baseline = cv2.getTextSize(label, font, 0.6, 2)
            label_bg_y1 = max(y1 - text_height - 10, 0)
            cv2.rectangle(output_frame, (x1, label_bg_y1), (x1 + text_width, y1), box_color, cv2.FILLED)

            # Draw the final text label on the frame.
            cv2.putText(output_frame, label, (x1, y1 - 5), font, 0.6, font_color, 1)

    return output_frame
