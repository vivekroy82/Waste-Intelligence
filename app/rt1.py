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
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --forest: #153D32;
    --forest-deep: #102F28;
    --emerald: #16845B;
    --mint: #E8F3EC;
    --lime: #C5E878;
    --ink: #1E3029;
    --muted: #718078;
    --surface: #FFFFFF;
    --line: #E2EAE4;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 88% 2%, rgba(197,232,120,.16), transparent 24%),
        linear-gradient(180deg, #F7F9F6 0%, #F1F5F1 100%);
    color: var(--ink);
}

.block-container {
    max-width: 1440px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

.title {
    display: inline-block;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(2rem, 4vw, 2.8rem);
    line-height: 1.15;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: var(--forest);
    padding: .25rem 0 .35rem;
}

.subtitle {
    color: var(--muted);
    font-size: 1.02rem;
    font-weight: 500;
    margin-top: .25rem;
    margin-bottom: 1.1rem;
}

h1, h2, h3 {
    color: var(--forest) !important;
    font-family: 'Manrope', sans-serif !important;
    letter-spacing: -.45px;
}

h2 { font-weight: 800 !important; }
h3 { font-weight: 700 !important; }

p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
    color: var(--ink);
}

hr {
    border-color: var(--line) !important;
    margin: 1.4rem 0 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--forest) 0%, var(--forest-deep) 100%);
    border-right: 1px solid rgba(255,255,255,.08);
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

section[data-testid="stSidebar"] * {
    color: #F2F7F3 !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255,255,255,.07);
    border: 1px solid rgba(255,255,255,.10);
    border-radius: 12px;
    padding: .55rem .75rem;
    margin: .25rem 0;
    transition: all .2s ease;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(197,232,120,.15);
    border-color: rgba(197,232,120,.45);
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    color: #F2F7F3 !important;
    font-weight: 600;
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.18) !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #16845B 0%, #116A4A 100%);
    color: #FFFFFF !important;
    border: 0;
    border-radius: 12px;
    padding: .68rem 1.35rem;
    min-height: 2.8rem;
    font-weight: 700;
    box-shadow: 0 7px 18px rgba(22,132,91,.18);
    transition: transform .18s ease, box-shadow .18s ease, filter .18s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(135deg, #116A4A 0%, #0D563D 100%);
    color: #FFFFFF !important;
    transform: translateY(-2px);
    box-shadow: 0 10px 22px rgba(22,132,91,.25);
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,.78);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 1rem 1.1rem .7rem;
    box-shadow: 0 8px 24px rgba(21,61,50,.045);
}

[data-testid="stFileUploader"] label {
    color: var(--forest) !important;
    font-weight: 700;
}

[data-testid="stFileUploader"] section {
    background: #F7FBF7 !important;
    border: 1.5px dashed #82B99A !important;
    border-radius: 14px !important;
}

[data-testid="stFileUploader"] section:hover {
    border-color: var(--emerald) !important;
    background: #F0F8F2 !important;
}

[data-testid="stFileUploader"] button {
    background: var(--forest) !important;
    color: white !important;
    border: 0 !important;
    border-radius: 9px !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: var(--surface);
    padding: 1.15rem 1.25rem;
    border-radius: 16px;
    border: 1px solid var(--line);
    box-shadow: 0 8px 22px rgba(21,61,50,.055);
    transition: transform .18s ease, box-shadow .18s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 26px rgba(21,61,50,.09);
}

div[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: var(--forest) !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

/* Images and data tables */
[data-testid="stImage"] img {
    border-radius: 16px;
    border: 1px solid var(--line);
    box-shadow: 0 8px 24px rgba(21,61,50,.07);
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
    background: white;
}

/* Alerts, expanders and progress */
[data-testid="stAlert"] {
    border-radius: 13px;
    border-width: 1px;
}

details[data-testid="stExpander"] {
    background: white;
    border: 1px solid var(--line);
    border-radius: 13px;
    margin: .45rem 0;
    overflow: hidden;
}

details[data-testid="stExpander"] summary {
    font-weight: 700;
}

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, var(--emerald), #9BCB62);
    border-radius: 99px;
}

[data-testid="stSpinner"] {
    color: var(--emerald);
}

/* Radio and select controls */
.stRadio > label, .stSelectbox > label {
    color: var(--forest) !important;
    font-weight: 700 !important;
}

[data-baseweb="select"] > div {
    border-radius: 10px;
    border-color: var(--line);
}

/* Footer */
[data-testid="stCaptionContainer"] {
    color: var(--muted) !important;
    text-align: center;
    padding-top: .5rem;
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .title {
        font-size: 1.9rem;
    }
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