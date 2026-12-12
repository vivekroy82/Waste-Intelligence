import streamlit as st
import torch
import tempfile
import pandas as pd

from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from collections import Counter

from classifier import load_model, predict_image


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

YOLO_MODEL_PATH = (
    PROJECT_ROOT
    / "runs"
    / "detect"
    / "taco_yolo11n_1024"
    / "weights"
    / "best.pt"
)

DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Waste Intelligence",
    page_icon="♻️",
    layout="wide"
)


# ==========================================
# 3. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f8f5;
    color: #26382d;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.title {
    font-size: 38px;
    font-weight: 800;
    color: #176b45;
}

.subtitle {
    color: #52675a;
    font-size: 17px;
}

section[data-testid="stSidebar"] {
    background-color: #e5efe8;
}

section[data-testid="stSidebar"] * {
    color: #26382d !important;
}

[data-testid="stFileUploader"] {
    color: #26382d;
}

div[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #dce9df;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}

div[data-testid="stMetricLabel"] {
    color: #52675a;
}

div[data-testid="stMetricValue"] {
    color: #176b45;
    font-weight: 700;
}

h1, h2, h3 {
    color: #176b45;
}

.stButton > button {
    background-color: #198754;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #126b40;
    color: white;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #dce9df;
    border-radius: 10px;
}

[data-testid="stFileUploader"] label {
    color: #26382d !important;
    font-weight: 600;
}

[data-testid="stFileUploader"] section {
    background-color: #ffffff !important;
    border: 1px dashed #198754 !important;
    border-radius: 12px;
}

[data-testid="stFileUploader"] button {
    background-color: #198754 !important;
    color: white !important;
    border: none !important;
}

[data-testid="stFileUploader"] small {
    color: #52675a !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD MODELS
# ==========================================

@st.cache_resource
def get_classifier():

    model, classes = load_model()

    return model, classes


@st.cache_resource
def get_detector():

    if not YOLO_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {YOLO_MODEL_PATH}"
        )

    return YOLO(str(YOLO_MODEL_PATH))


# ==========================================
# 5. RECYCLING RECOMMENDATIONS
# ==========================================

recommendations = {

    "cardboard":
        "Keep cardboard clean and dry. Flatten it before recycling.",

    "paper":
        "Separate clean paper from wet or contaminated waste.",

    "plastic":
        "Clean plastic containers and check local recycling rules.",

    "glass":
        "Separate glass from other waste. Handle broken glass carefully.",

    "metal":
        "Separate metal cans and containers for metal recycling.",

    "trash":
        "Dispose of non-recyclable or contaminated waste according to local guidelines."
}


# ==========================================
# 6. APPLICATION HEADER
# ==========================================

st.markdown(
    '<div class="title">♻️ Waste Intelligence Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered waste classification and multi-object detection'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 7. SIDEBAR
# ==========================================

st.sidebar.title("Navigation")

mode = st.sidebar.radio(
    "Select Analysis Mode",
    [
        "Waste Classification",
        "Waste Object Detection"
    ]
)

st.sidebar.divider()

st.sidebar.write("### Model Information")
st.sidebar.write("Classification: MobileNetV2")
st.sidebar.write("Detection: YOLO11n Experiment B")
st.sidebar.write(f"Device: {DEVICE}")


# ==========================================
# 8. IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption="Input Image",
        use_container_width=True
    )

    st.divider()

    # ======================================
    # 9. WASTE CLASSIFICATION
    # ======================================

    if mode == "Waste Classification":

        st.subheader("Waste Classification")

        if st.button("Classify Waste", type="primary"):

            try:

                with st.spinner("Classifying image..."):

                    classifier, class_names = get_classifier()

                    with tempfile.NamedTemporaryFile(
                        suffix=".jpg"
                    ) as temp_file:

                        image.save(temp_file.name)

                        result = predict_image(
                            temp_file.name,
                            classifier,
                            class_names
                        )

                predicted_class = result["class"]
                confidence = result["confidence"]

                # Class probability distribution
                st.subheader("Class Probability Distribution")

                probabilities = result["probabilities"]

                probability_df = pd.DataFrame({
                    "Waste Category": list(probabilities.keys()),
                    "Probability (%)": list(probabilities.values())
                })

                probability_df = probability_df.sort_values(
                    "Probability (%)",
                    ascending=False
                )

                for _, row in probability_df.iterrows():

                    category = row["Waste Category"]
                    score = row["Probability (%)"]

                    st.write(
                        f"**{category.capitalize()} — {score:.2f}%**"
                    )

                    st.progress(
                        min(int(round(score)), 100)
                    )

                # Classification results
                st.subheader("Classification Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Predicted Category",
                    predicted_class.capitalize()
                )

                col2.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

                if confidence < 50:

                    st.warning(
                        "Low-confidence prediction. "
                        "The model could not classify this image reliably. "
                        "Please try another image."
                    )

                else:

                    st.success("Classification completed!")

                    st.subheader(
                        "Waste Management Recommendation"
                    )

                    st.info(
                        recommendations.get(
                            predicted_class.lower(),
                            "Follow local waste disposal guidelines."
                        )
                    )

            except Exception as error:

                st.error(f"Classification error: {error}")

    # ======================================
    # 10. YOLO OBJECT DETECTION
    # ======================================

    elif mode == "Waste Object Detection":

        st.subheader("Multi-Object Waste Detection")

        if st.button("Detect Waste Objects", type="primary"):

            try:

                with st.spinner("Detecting waste objects..."):

                    detector = get_detector()

                    results = detector.predict(
                        source=image,
                        imgsz=1024,
                        conf=0.40,
                        device=DEVICE,
                        verbose=False
                    )

                result = results[0]

                annotated_image = result.plot()
                annotated_image = annotated_image[:, :, ::-1]

                st.success("Detection completed!")

                st.subheader("Detection Results")

                st.image(
                    annotated_image,
                    caption="Detected Waste Objects",
                    use_container_width=True
                )

                boxes = result.boxes

                if boxes is not None and len(boxes) > 0:

                    class_ids = boxes.cls.cpu().numpy().astype(int)
                    confidences = boxes.conf.cpu().numpy()

                    st.metric(
                        "Total Objects Detected",
                        len(boxes)
                    )

                    st.subheader("Detected Object Details")

                    detection_data = []

                    for class_id, confidence in zip(
                        class_ids,
                        confidences
                    ):

                        detection_data.append({
                            "Waste Category": detector.names[class_id],
                            "Confidence": f"{confidence * 100:.2f}%"
                        })

                    st.dataframe(
                        detection_data,
                        use_container_width=True,
                        hide_index=True
                    )

                    # LOW-CONFIDENCE DETECTION WARNING

                    low_confidence = [
                        item for item in detection_data
                        if float(
                            item["Confidence"].replace("%", "")
                        ) < 50
                    ]

                    if low_confidence:

                        st.warning(
                            f"{len(low_confidence)} detection(s) have "
                            "confidence below 50%. "
                            "These predictions may be unreliable."
                        )

                        for item in low_confidence:

                            st.write(
                                f"⚠️ {item['Waste Category']}: "
                                f"{item['Confidence']}"
                            )

                    else:

                        st.success(
                            "All detected objects have confidence "
                            "of at least 50%."
                        )

                    # ======================================
                    # WASTE ANALYTICS
                    # ======================================

                    st.divider()

                    st.subheader("Waste Analytics")

                    category_counts = Counter(
                        item["Waste Category"]
                        for item in detection_data
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Unique Waste Categories",
                        len(category_counts)
                    )

                    col2.metric(
                        "Total Detected Objects",
                        len(detection_data)
                    )

                    st.write("### Waste Category Distribution")

                    st.bar_chart(dict(category_counts))

                    # ======================================
                    # SMART WASTE RECOMMENDATIONS
                    # ======================================

                    waste_recommendations = {

                        "Food waste":
                            "Separate food scraps from recyclable materials. "
                            "Consider composting suitable organic waste.",

                        "Plastic film":
                            "Keep plastic film separate. Check whether a local "
                            "recycling facility accepts flexible plastic packaging.",

                        "Plastic bottle":
                            "Empty and clean the bottle. Follow local plastic "
                            "recycling guidelines.",

                        "Glass bottle":
                            "Separate glass bottles for recycling. Handle broken "
                            "glass carefully.",

                        "Aluminium foil":
                            "Clean foil before recycling where local facilities accept it.",

                        "Paper":
                            "Keep paper clean and dry before placing it in paper recycling."
                    }

                    st.write("### Smart Waste Recommendations")

                    for category, count in category_counts.items():

                        recommendation = waste_recommendations.get(
                            category,
                            "Separate this waste category and check local "
                            "waste-management guidelines."
                        )

                        with st.expander(
                            f"{category} — {count} detected"
                        ):

                            st.info(recommendation)

                else:

                    st.warning(
                        "No objects detected. Try another image."
                    )

            except Exception as error:

                st.error(f"Detection error: {error}")


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Waste Intelligence | AI-Based Waste Classification "
    "and Detection System"
)