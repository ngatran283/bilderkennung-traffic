import streamlit as st
from pathlib import Path
from PIL import Image
import pandas as pd
import tempfile
import numpy as np
import cv2
import yaml
from pipeline import run_pipeline, load_models

st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦", # You can use emojis as icons!
    layout="centered",
    initial_sidebar_state="auto"
)


@st.cache_resource
def get_models_and_names():
    """
    Loads and caches the AI models and class names.
    This function will only be run once, on the first app load.
    """
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DETECTOR_PATH = PROJECT_ROOT / "src/runs/detect/train-2/weights/best.pt"
    CLASSIFIER_PATH = PROJECT_ROOT / "src/models/traffic_sign_classifier.keras"
    CLASS_NAMES_PATH = PROJECT_ROOT / "gtsrb_dataset.yaml"
    try:
        with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
            sign_names = dict(enumerate(yaml.safe_load(f)["names"]))  # {0: 'Speed limit (20km/h)', ...}
    except FileNotFoundError:
        print(f"❌ ERROR: Class names file not found at {CLASS_NAMES_PATH}. Cannot proceed.")
        sign_names = None
    detector, classifier = load_models(DETECTOR_PATH, CLASSIFIER_PATH)
    return detector, classifier, sign_names

yolo_detector, cnn_classifier, sign_names = get_models_and_names()
st.sidebar.title("Configuration")
app_mode = st.sidebar.radio(
    "Choose the processing mode:",
    ["Image", "Video"]
)
st.sidebar.markdown("---")
st.title("🚦 Traffic Sign Detection and Recognition")

st.write(
    "Welcome! This application uses a two-stage deep learning pipeline "
    "to detect and classify traffic signs in an image."
)
st.write(
    "Upload an image of a road scene, and the system will draw bounding "
    "boxes around any detected signs and label them with their classification."
)
st.markdown("---")
if app_mode == "Image":
    st.header("Process a Single Image")

    uploaded_image_file = st.file_uploader(
        "Choose an image of a road scene",
        type=["jpg", "png", "jpeg","ppm"]
    )

    if uploaded_image_file is not None:
        pil_image = Image.open(uploaded_image_file)

        col1, col2 = st.columns(2)
        with col1:
            st.image(pil_image, caption="Your Uploaded Image", use_column_width=True)

        with col2:
            with st.spinner("🔍 Detecting and classifying signs..."):
                if yolo_detector and cnn_classifier and sign_names:
                    image_np_bgr = cv2.cvtColor(np.array(pil_image.convert('RGB')), cv2.COLOR_RGB2BGR)
                    annotated_image_bgr, _ = run_pipeline(image_np_bgr, yolo_detector, cnn_classifier, sign_names)

                    if annotated_image_bgr is not None:
                        annotated_image_rgb = cv2.cvtColor(annotated_image_bgr, cv2.COLOR_BGR2RGB)
                        st.image(annotated_image_rgb, caption="Processed Image", use_column_width=True)
                        st.success("Processing complete!")
                    else:
                        st.error("The processing pipeline failed.")
                else:
                    st.error("Models are not loaded.")

# --- Video Processing Mode ---
elif app_mode == "Video":
    st.header("Process a Video File")

    uploaded_video_file = st.file_uploader(
        "Choose a video file",
        type=["mp4", "mov", "avi", "m4v"]
    )

    if uploaded_video_file is not None:
        # Create a temporary file to save the uploaded video
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video_file.read())

        # Display the uploaded video
        st.video(tfile.name)

        if st.button("Process this Video"):
            # Start processing
            with st.spinner("Processing video... This may take a while depending on video length."):

                # Open the video file for reading
                cap = cv2.VideoCapture(tfile.name)

                # Get video properties
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = int(cap.get(cv2.CAP_PROP_FPS))

                # Define the path for the output video
                output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    # Process the frame using our pipeline
                    annotated_frame, _ = run_pipeline(frame, yolo_detector, cnn_classifier, sign_names)

                    # Write the annotated frame to the output video
                    out.write(annotated_frame)

                # Release resources
                cap.release()
                out.release()

                st.success("Video processing complete!")

                # Display the processed video
                st.video(output_path)