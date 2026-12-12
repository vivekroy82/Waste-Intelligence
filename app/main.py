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
    color: #FFFFFF !important;
    border: 0 !important;
    border-radius: 9px !important;
}
[data-testid="stFileUploader"] button *,
[data-testid="stFileUploader"] button p,
[data-testid="stFileUploader"] button span {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] span {
    color: #64756C !important;
    opacity: 1 !important;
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
/* Low-confidence warning text */
div[data-testid="stAlert"] {
    color: #FFFFFF !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] div {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Make top toolbar text and icons white */
[data-testid="stToolbar"],
[data-testid="stToolbar"] *,
[data-testid="stAppDeployButton"],
[data-testid="stAppDeployButton"] *,
[data-testid="stMainMenu"] * {
    color: #FFFFFF !important;
    
}

/* Interactive feature cards */
.feature-card {
    background: linear-gradient(145deg, #123f32, #176b50);
    color: #ffffff;
    padding: 25px;
    border-radius: 16px;
    min-height: 165px;
    border: 1px solid rgba(255,255,255,0.15);
    transition: all 0.25s ease;
    box-shadow: 0 5px 15px rgba(15, 60, 45, 0.10);
}

.feature-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 12px 25px rgba(15, 60, 45, 0.20);
}

.feature-card h3 {
    color: #ffffff !important;
    font-size: 20px;
    margin-bottom: 12px;
}

.feature-card p {
    color: #e1f2e9 !important;
    font-size: 14px;
    line-height: 1.6;
}

.section-heading {
    color: #164b3b;
    font-size: 25px;
    font-weight: 750;
    margin-top: 35px;
    margin-bottom: 18px;
}

.step-card {
    background: #ffffff;
    border: 1px solid #d6e8de;
    border-radius: 14px;
    padding: 20px;
    min-height: 125px;
    transition: 0.2s ease;
}

.step-card:hover {
    border-color: #23865d;
    transform: translateY(-4px);
}

.step-card h3 {
    color: #16734f !important;
}

.step-card p {
    color: #52675e !important;
    font-size: 14px;
}

/* Rotating slogans in the top black toolbar */
.slogan-slider {
    position: fixed;
    top: 17px;
    left: 30%;
    transform: translateX(-50%);
    z-index: 999999;
    height: 28px;
    width: 480px;
    text-align: center;
    pointer-events: none;
}

.slogan-slider span {
    position: absolute;
    left: 0;
    right: 0;
    color: #ffffff;
    font-size: 20px;
    font-weight: 600;
    letter-spacing: 0.5px;
    opacity: 0;
    animation: sloganFade 16s infinite;
}

.slogan-slider span:nth-child(1) { animation-delay: 0s; }
.slogan-slider span:nth-child(2) { animation-delay: 4s; }
.slogan-slider span:nth-child(3) { animation-delay: 8s; }
.slogan-slider span:nth-child(4) { animation-delay: 12s; }

@keyframes sloganFade {
    0% { opacity: 0; }
    5% { opacity: 1; }
    20% { opacity: 1; }
    25% { opacity: 0; }
    100% { opacity: 0; }
}

/* WasteBot animated assistant */
.wastebot {
    position: fixed;
    bottom: 28px;
    right: 28px;
    z-index: 999999;
    width: 62px;
    height: 62px;
    border-radius: 50%;
    background: linear-gradient(135deg, #087f50, #20a56d);
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 29px;
    box-shadow: 0 0 0 0 rgba(32,165,109,0.6);
    animation: botPulse 2s infinite;
    cursor: pointer;
}

@keyframes botPulse {
    0% { box-shadow: 0 0 0 0 rgba(32,165,109,0.55); }
    70% { box-shadow: 0 0 0 15px rgba(32,165,109,0); }
    100% { box-shadow: 0 0 0 0 rgba(32,165,109,0); }
}

.bot-heading {
    color: #ffffff;
    background: linear-gradient(120deg,#104535,#16875b);
    padding: 15px;
    border-radius: 12px;
    font-weight: 700;
}

.bot-message {
    background: #e8f5ed;
    color: #164b36;
    padding: 12px;
    border-radius: 12px;
    margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="slogan-slider">
    <span>♻️ Keep It Clean, Keep It Green.</span>
    <span>🌍 A Cleaner Planet Starts With Us.</span>
    <span>🌱 Reduce Waste. Reuse More. Recycle Better.</span>
    <span>💚 Smart Technology for a Sustainable Future.</span>
</div>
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
    '<div class="title">♻️ Waste Intelligence </div>',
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
<div style="
    background: linear-gradient(115deg, #153D32 0%, #1B6349 68%, #2C8057 100%);
    border-radius: 20px;
    padding: 1.35rem 1.6rem;
    color: #FFFFFF;
    margin: .2rem 0 1.15rem 0;
    box-shadow: 0 12px 28px rgba(21,61,50,.13);
">
    <div style="font-size:.76rem; letter-spacing:1.5px; text-transform:uppercase;
                color:#C5E878; font-weight:800; margin-bottom:.35rem;">
        Smart waste analysis
    </div>
    <div style="font-family:Manrope,sans-serif; font-size:1.45rem;
                font-weight:800; color:#FFFFFF; margin-bottom:.3rem;">
        Turn waste images into useful insights.
    </div>
    <div style="color:#E3F0E8; font-size:.94rem;">
        Upload an image to classify a waste material or detect multiple waste objects.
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



st.markdown(
    '<div class="section-heading">Explore Waste Intelligence</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h3>♻️ Waste Classification</h3>
        <p>Identify waste materials using the MobileNetV2 deep learning model across six categories.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h3>🔍 Object Detection</h3>
        <p>Locate and identify multiple waste objects in an image using the YOLO11 detection model.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <h3>🌱 Smart Recommendations</h3>
        <p>Explore waste categories and receive disposal and recycling recommendations.</p>
    </div>
    """, unsafe_allow_html=True)


st.markdown(
    '<div class="section-heading">How It Works</div>',
    unsafe_allow_html=True
)

step1, step2, step3 = st.columns(3)

with step1:
    st.markdown("""
    <div class="step-card">
        <h3>01 · Upload</h3>
        <p>Choose a waste image from your device.</p>
    </div>
    """, unsafe_allow_html=True)

with step2:
    st.markdown("""
    <div class="step-card">
        <h3>02 · Analyse</h3>
        <p>Our trained AI model processes the uploaded image.</p>
    </div>
    """, unsafe_allow_html=True)

with step3:
    st.markdown("""
    <div class="step-card">
        <h3>03 · Discover</h3>
        <p>View predictions, confidence scores and waste insights.</p>
    </div>
    """, unsafe_allow_html=True)



# ================= WASTEBOT DEMO ASSISTANT =================

st.markdown("""
<div class="bot-heading">
    🤖 WasteBot | Your Waste Management Assistant
    <br>
    <small>Your interactive recycling guide · Demo Mode</small>
</div>
""", unsafe_allow_html=True)

if "bot_messages" not in st.session_state:
    st.session_state.bot_messages = [
        {
            "role": "assistant",
            "content": "Hello! 👋 I'm WasteBot. Ask me anything about waste segregation and recycling!"
        }
    ]

# Display conversation
for message in st.session_state.bot_messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Suggested questions
st.caption("Try asking:")
q1, q2, q3 = st.columns(3)

with q1:
    if st.button("♻️ Recycle plastic"):
        st.session_state.bot_question = "How can I recycle plastic?"

with q2:
    if st.button("🗑️ Waste segregation"):
        st.session_state.bot_question = "How should I segregate waste?"

with q3:
    if st.button("🌱 Reduce waste"):
        st.session_state.bot_question = "How can I reduce waste?"

# Chat input
prompt = st.chat_input("Ask WasteBot something...")

if "bot_question" in st.session_state:
    prompt = st.session_state.pop("bot_question")

if prompt:
    st.session_state.bot_messages.append(
        {"role": "user", "content": prompt}
    )

    question = prompt.lower()

    if "plastic" in question:
        answer = "♻️ Clean plastic containers before recycling them. Separate recyclable plastic from contaminated waste."

    elif "segregat" in question:
        answer = "🗑️ Separate wet waste, dry recyclable waste and hazardous waste. Use designated bins for each category."

    elif "reduce" in question:
        answer = "🌱 Avoid single-use plastics, reuse containers, compost organic waste and choose recyclable packaging."

    elif "glass" in question:
        answer = "🍾 Keep glass separate from other recyclables. Handle broken glass carefully and follow local disposal guidelines."

    elif "paper" in question:
        answer = "📄 Keep paper clean and dry before sending it for recycling. Avoid mixing it with food-contaminated waste."

    else:
        answer = "🌍 I can help with basic waste segregation, recycling and disposal guidance. Try asking about plastic, glass, paper or waste segregation!"

    st.session_state.bot_messages.append(
        {"role": "assistant", "content": answer}
    )

    st.rerun()
# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Waste Intelligence | AI-Based Waste Classification "
    "and Detection System"
)

# ================= FLOATING WASTEBOX MASCOT =================

import textwrap

st.markdown(textwrap.dedent("""
<style>
.wastebox-widget {
    position: fixed;
    right: 25px;
    bottom: 95px;
    z-index: 999999;
    display: flex;
    flex-direction: column;
    align-items: center;
    animation: wb-float 3s ease-in-out infinite;
}

.wastebox-label {
    background: white;
    color: #075d35;
    border: 2px solid #24a85a;
    border-radius: 20px;
    padding: 6px 15px;
    font-weight: 800;
    font-size: 14px;
    margin-bottom: 9px;
    box-shadow: 0 4px 12px #0002;
}

.wastebox-bin {
    width: 82px;
    height: 88px;
    background: linear-gradient(145deg, #43e477, #07813e);
    border: 4px solid #075d35;
    border-radius: 17px 17px 22px 22px;
    position: relative;
    box-shadow: 0 7px 18px #064d302e;
}

.wastebox-lid {
    position: absolute;
    width: 96px;
    height: 14px;
    left: -11px;
    top: -12px;
    background: #27c966;
    border: 3px solid #075d35;
    border-radius: 12px;
}

.wastebox-eyes {
    display: flex;
    justify-content: center;
    gap: 17px;
    margin-top: 23px;
}

.wastebox-eye {
    width: 19px;
    height: 23px;
    background: white;
    border-radius: 50%;
    position: relative;
}

.wastebox-eye:after {
    content: "";
    position: absolute;
    width: 10px;
    height: 13px;
    background: #10251b;
    border-radius: 50%;
    left: 5px;
    top: 6px;
}

.wastebox-cheeks {
    display: flex;
    justify-content: space-between;
    padding: 0 8px;
    margin-top: -1px;
}

.wastebox-cheeks span {
    width: 11px;
    height: 7px;
    background: #ff9999;
    border-radius: 50%;
}

.wastebox-smile {
    width: 19px;
    height: 10px;
    background: #10251b;
    border-radius: 3px 3px 13px 13px;
    margin: -2px auto 0;
}

.wastebox-recycle {
    color: white;
    text-align: center;
    font-size: 21px;
    margin-top: 3px;
}

@keyframes wb-float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-8px); }
}
</style>

<div class="wastebox-widget">
    <div class="wastebox-label">WasteBox</div>
    <div class="wastebox-bin">
        <div class="wastebox-lid"></div>
        <div class="wastebox-eyes">
            <div class="wastebox-eye"></div>
            <div class="wastebox-eye"></div>
        </div>
        <div class="wastebox-cheeks">
            <span></span>
            <span></span>
        </div>
        <div class="wastebox-smile"></div>
        <div class="wastebox-recycle">♻</div>
    </div>
</div>
"""), unsafe_allow_html=True)