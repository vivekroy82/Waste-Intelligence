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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--navy:#101B2D;--navy2:#17263B;--teal:#0F9D91;--teal2:#087F78;--cyan:#38BDF8;--amber:#F4B942;--canvas:#F3F6FA;--surface:#FFFFFF;--ink:#172338;--muted:#64748B;--border:#DFE6EF}
html,body,[class*="css"]{font-family:'Inter',sans-serif}
.stApp{background:var(--canvas);color:var(--ink)}
.block-container{max-width:1480px;padding:2rem 2.4rem 3rem}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;color:var(--navy)!important;letter-spacing:-.5px}
h2{font-weight:700!important} h3{font-weight:600!important}
.title{font-family:'Space Grotesk',sans-serif;color:var(--navy);font-size:clamp(2rem,3.4vw,2.7rem);line-height:1.12;font-weight:700;letter-spacing:-1.4px;padding:.1rem 0 .25rem}
.subtitle{color:var(--muted);font-size:.98rem;font-weight:500;margin:.35rem 0 1.1rem}
p,label,.stMarkdown{color:var(--ink)}
hr{border-color:var(--border)!important;margin:1.35rem 0!important}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#101B2D 0%,#17263B 100%);border-right:1px solid #26364B}
section[data-testid="stSidebar"]>div{padding-top:1.8rem}
section[data-testid="stSidebar"] *{color:#E8EEF6!important}
section[data-testid="stSidebar"] h1,section[data-testid="stSidebar"] h2,section[data-testid="stSidebar"] h3{color:#FFF!important}
section[data-testid="stSidebar"] [data-testid="stRadio"] label{background:rgba(255,255,255,.045);border:1px solid rgba(203,213,225,.13);border-radius:10px;padding:.52rem .72rem;margin:.28rem 0;transition:.18s ease}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:rgba(15,157,145,.18);border-color:rgba(56,189,248,.42)}
section[data-testid="stSidebar"] [data-testid="stRadio"] label p{color:#E8EEF6!important;font-weight:600}
section[data-testid="stSidebar"] hr{border-color:#34445A!important}
.stButton>button,.stDownloadButton>button{background:linear-gradient(110deg,var(--teal2),var(--teal))!important;color:#FFF!important;border:1px solid transparent!important;border-radius:10px!important;min-height:2.7rem;padding:.62rem 1.25rem;font-weight:700;box-shadow:0 5px 14px rgba(15,157,145,.18);transition:transform .18s ease,box-shadow .18s ease}
.stButton>button:hover,.stDownloadButton>button:hover{color:#FFF!important;transform:translateY(-1px);box-shadow:0 8px 18px rgba(15,157,145,.25)}
[data-testid="stFileUploader"]{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:1rem 1.1rem .7rem;box-shadow:0 4px 16px rgba(16,27,45,.045)}
[data-testid="stFileUploader"] label{color:var(--navy)!important;font-weight:700}
[data-testid="stFileUploader"] section{background:#F7FAFC!important;border:1.5px dashed #8ABDB8!important;border-radius:10px!important}
[data-testid="stFileUploader"] section:hover{background:#F0FAF9!important;border-color:var(--teal)!important}
[data-testid="stFileUploader"] button{background:var(--navy2)!important;color:#FFF!important;border:0!important;border-radius:8px!important}
[data-testid="stFileUploader"] button *,[data-testid="stFileUploader"] button p,[data-testid="stFileUploader"] button span{color:#FFF!important;fill:#FFF!important}
[data-testid="stFileUploader"] small,[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"],[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] span{color:#64748B!important;opacity:1!important}
div[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--border);border-radius:13px;padding:1rem 1.15rem;box-shadow:0 4px 16px rgba(16,27,45,.045);transition:.18s ease}
div[data-testid="stMetric"]:hover{transform:translateY(-2px);border-color:#A8D8D3;box-shadow:0 8px 20px rgba(16,27,45,.08)}
div[data-testid="stMetricLabel"]{color:var(--muted)!important;font-weight:600}
div[data-testid="stMetricValue"]{color:var(--navy)!important;font-family:'Space Grotesk',sans-serif;font-weight:700}
[data-testid="stImage"] img{border:1px solid var(--border);border-radius:13px;box-shadow:0 5px 18px rgba(16,27,45,.07)}
div[data-testid="stDataFrame"]{border:1px solid var(--border);border-radius:11px;overflow:hidden;background:#FFF}
/* High-contrast alert styling: readable text on every alert type */
[data-testid="stAlert"]{
    border-radius:10px!important;
    border:1px solid transparent!important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div,
[data-testid="stAlert"] label{
    color:inherit!important;
    opacity:1!important;
}
[data-testid="stAlert"][kind="warning"],
[data-testid="stAlert"]:has([data-testid="stIconWarning"]){
    background:#FFF4D6!important;
    border-color:#E7B65A!important;
    color:#684B12!important;
}
[data-testid="stAlert"][kind="success"],
[data-testid="stAlert"]:has([data-testid="stIconSuccess"]){
    background:#E7F6ED!important;
    border-color:#91CDA8!important;
    color:#14532D!important;
}
[data-testid="stAlert"][kind="error"],
[data-testid="stAlert"]:has([data-testid="stIconError"]){
    background:#FDECEC!important;
    border-color:#E9A3A3!important;
    color:#8B1E1E!important;
}
[data-testid="stAlert"][kind="info"],
[data-testid="stAlert"]:has([data-testid="stIconInfo"]){
    background:#EAF4FF!important;
    border-color:#9CC8F2!important;
    color:#164A75!important;
}
details[data-testid="stExpander"]{background:#FFF;border:1px solid var(--border);border-radius:10px;margin:.4rem 0;overflow:hidden}
details[data-testid="stExpander"] summary{font-weight:600}
.stProgress>div>div>div>div{background:linear-gradient(90deg,var(--teal),var(--cyan));border-radius:99px}
.stRadio>label,.stSelectbox>label{color:var(--navy)!important;font-weight:700!important}
[data-baseweb="select"]>div{border-radius:9px;border-color:var(--border)}
[data-testid="stCaptionContainer"]{color:var(--muted)!important}
@media(max-width:768px){.block-container{padding:1.2rem 1rem 2rem}.title{font-size:1.85rem}}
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

st.markdown("""
<div style="display:flex;align-items:center;justify-content:space-between;gap:1.2rem;
background:linear-gradient(105deg,#101B2D 0%,#172F43 65%,#0B7774 100%);
border:1px solid rgba(56,189,248,.22);border-radius:14px;padding:1.15rem 1.4rem;
margin:.2rem 0 1.1rem;box-shadow:0 8px 22px rgba(16,27,45,.10)">
 <div>
  <div style="font-size:.70rem;letter-spacing:1.4px;text-transform:uppercase;color:#7DD3FC;font-weight:800;margin-bottom:.35rem">
   COMPUTER VISION • WASTE ANALYTICS
  </div>
  <div style="font-family:'Space Grotesk',sans-serif;font-size:1.25rem;line-height:1.25;font-weight:700;color:#FFFFFF">
   Intelligent waste recognition platform
  </div>
  <div style="font-size:.88rem;color:#D5E3ED;margin-top:.25rem">
   Analyse an image with waste classification or multi-object detection.
  </div>
 </div>
 <div style="flex-shrink:0;border:1px solid rgba(125,211,252,.35);background:rgba(15,157,145,.16);border-radius:10px;padding:.55rem .8rem;color:#A7F3D0;font-size:.76rem;font-weight:700">
  AI SYSTEM
 </div>
</div>
""", unsafe_allow_html=True)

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