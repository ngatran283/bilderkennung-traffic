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
    page_title="Verkehrszeichenerkennung",
    page_icon="🚦",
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
    DETECTOR_PATH = PROJECT_ROOT / "src/models/best.onnx"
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

st.sidebar.title("Einstellungen")
app_mode = st.sidebar.radio(
    "Verarbeitungsmodus wählen:",
    ["Bild", "Video"]
)
st.sidebar.markdown("---")
st.sidebar.header("Übersicht: 43 Klassen")
st.sidebar.image(str(Path(__file__).parent / "43klasse.png"), use_column_width=True)

st.title("🚦 Verkehrszeichenerkennung")

st.write(
    "Diese Anwendung nutzt eine zweistufige Deep-Learning-Pipeline, "
    "um Verkehrszeichen in Bildern zu erkennen und zu klassifizieren."
)
st.write(
    "Laden Sie ein Straßenbild hoch. Das System zeichnet Begrenzungsrahmen "
    "um erkannte Zeichen und beschriftet sie mit der Klassifikation."
)
st.markdown("---")
if app_mode == "Bild":
    st.header("Einzelbild verarbeiten")

    uploaded_image_file = st.file_uploader(
        "Straßenbild auswählen",
        type=["jpg", "png", "jpeg", "ppm"]
    )

    if uploaded_image_file is not None:
        pil_image = Image.open(uploaded_image_file)

        col1, col2 = st.columns(2)
        with col1:
            st.image(pil_image, caption="Hochgeladenes Bild", use_column_width=True)

        with col2:
            with st.spinner("🔍 Zeichen werden erkannt und klassifiziert..."):
                if yolo_detector and cnn_classifier and sign_names:
                    image_np_bgr = cv2.cvtColor(np.array(pil_image.convert('RGB')), cv2.COLOR_RGB2BGR)
                    annotated_image_bgr, _ = run_pipeline(image_np_bgr, yolo_detector, cnn_classifier, sign_names)

                    if annotated_image_bgr is not None:
                        annotated_image_rgb = cv2.cvtColor(annotated_image_bgr, cv2.COLOR_BGR2RGB)
                        st.image(annotated_image_rgb, caption="Verarbeitetes Bild", use_column_width=True)
                        st.success("Verarbeitung abgeschlossen!")
                    else:
                        st.error("Die Verarbeitungs-Pipeline ist fehlgeschlagen.")
                else:
                    st.error("Modelle konnten nicht geladen werden.")

# --- Video-Verarbeitungsmodus ---
elif app_mode == "Video":
    st.header("Video verarbeiten")

    uploaded_video_file = st.file_uploader(
        "Videodatei auswählen",
        type=["mp4", "mov", "avi", "m4v"]
    )

    if uploaded_video_file is not None:
        suffix = Path(uploaded_video_file.name).suffix
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tfile.write(uploaded_video_file.read())
        tfile.close()

        st.video(tfile.name)

        PROCESS_EVERY_N_FRAMES = 5

        if st.button("Video verarbeiten"):
            cap = cv2.VideoCapture(tfile.name)

            fourcc = cv2.VideoWriter_fourcc(*'avc1')
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            progress_bar = st.progress(0, text="Video wird verarbeitet...")
            frame_idx = 0
            last_annotated = None

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % PROCESS_EVERY_N_FRAMES == 0 or last_annotated is None:
                    last_annotated, _ = run_pipeline(frame, yolo_detector, cnn_classifier, sign_names)

                out.write(last_annotated)
                frame_idx += 1

                if total_frames > 0:
                    progress_bar.progress(
                        min(frame_idx / total_frames, 1.0),
                        text=f"Video wird verarbeitet... {frame_idx}/{total_frames} Frames"
                    )

            cap.release()
            out.release()
            progress_bar.empty()

            st.success("Videoverarbeitung abgeschlossen!")
            st.video(output_path)