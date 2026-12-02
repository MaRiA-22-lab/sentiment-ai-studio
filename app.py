
import streamlit as st
import pandas as pd
import torch
import plotly.express as px
import plotly.graph_objects as go

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path
from datetime import datetime


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Sentiment AI Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_PATH = Path(__file__).parent / "sentiment_app_model"

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

COLORS = {
    "Negative": "#FF5C7A",
    "Neutral": "#F5B942",
    "Positive": "#24D5F5"
}

PAGES = [
    "Dashboard",
    "Single Prediction",
    "Batch Testing",
    "Analytics",
    "Model Information",
    "History"
]


# =========================================================
# SESSION STATE
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "history" not in st.session_state:
    st.session_state.history = []

if "batch_results" not in st.session_state:
    st.session_state.batch_results = None

if "single_result" not in st.session_state:
    st.session_state.single_result = None


def go_to(page):
    st.session_state.page = page


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* ================= GLOBAL ================= */

.stApp {
    background: #090B18;
    color: #F3F4FF;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1, h2, h3, h4 {
    color: #F3F4FF !important;
}

p, label, span {
    color: #C8CBE0;
}

/* ================= SIDEBAR ================= */

[data-testid="stSidebar"] {
    background: #111529 !important;
    border-right: 1px solid #30294B !important;
}

[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(
        180deg,
        #151A32 0%,
        #111529 55%,
        #1B1534 100%
    ) !important;
}

[data-testid="stSidebarContent"] {
    background: transparent !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #D9DDF5 !important;
}

[data-testid="stSidebar"] label {
    color: #E8EAFF !important;
}

/* Sidebar navigation options */

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 9px !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #1B2038 !important;
    border: 1px solid #303653 !important;
    border-radius: 11px !important;
    padding: 10px 13px !important;
    transition: all 0.2s ease !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #292448 !important;
    border-color: #9366FF !important;
}

/* Selected sidebar option */

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(
        90deg,
        #493078,
        #302653
    ) !important;
    border: 1px solid #9366FF !important;
    box-shadow: 0 0 15px rgba(147, 102, 255, 0.20);
}

/* ================= BUTTONS ================= */

.stButton > button {
    background: linear-gradient(
        100deg,
        #8055F5,
        #A16BFF
    );
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        100deg,
        #A16BFF,
        #24D5F5
    );
    border: none;
    box-shadow: 0 0 18px rgba(147, 102, 255, 0.35);
    transform: translateY(-2px);
}

/* ================= INPUTS ================= */

.stTextArea textarea,
.stTextInput input,
.stNumberInput input {
    background: #151A30 !important;
    color: white !important;
    border: 1px solid #343B5C !important;
    border-radius: 10px !important;
}

[data-baseweb="select"] > div {
    background: #151A30 !important;
    border-color: #343B5C !important;
    color: white !important;
}

/* ================= CARDS ================= */

.custom-card {
    background: linear-gradient(
        145deg,
        #171D35,
        #111629
    );
    border: 1px solid #303653;
    border-radius: 17px;
    padding: 23px;
    min-height: 145px;
    margin-bottom: 15px;
    transition: 0.2s ease;
}

.custom-card:hover {
    border-color: #9366FF;
    box-shadow: 0 0 20px rgba(147, 102, 255, 0.12);
}

.card-title {
    color: #A9B0D0;
    font-size: 14px;
    margin-bottom: 12px;
}

.card-value {
    color: #FFFFFF;
    font-size: 30px;
    font-weight: 800;
}

.card-description {
    color: #929AB9;
    font-size: 12px;
    margin-top: 8px;
}

/* ================= HERO ================= */

.hero {
    background: linear-gradient(
        120deg,
        #241B48,
        #15233D,
        #111629
    );
    border: 1px solid #493777;
    border-radius: 22px;
    padding: 35px;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #B9C0DE;
    font-size: 16px;
}

/* ================= SECTION ================= */

.section-title {
    font-size: 23px;
    font-weight: 800;
    margin-top: 25px;
    margin-bottom: 15px;
    color: #F3F4FF;
}

.small-muted {
    color: #929AB9;
    font-size: 13px;
}

/* ================= METRICS ================= */

[data-testid="stMetric"] {
    background: #151A30;
    border: 1px solid #303653;
    padding: 18px;
    border-radius: 13px;
}

[data-testid="stMetricLabel"] {
    color: #A9B0D0 !important;
}

[data-testid="stMetricValue"] {
    color: white !important;
}

/* ================= DATAFRAME ================= */

[data-testid="stDataFrame"] {
    border: 1px solid #303653;
    border-radius: 12px;
}

/* ================= DIVIDER ================= */

hr {
    border-color: #303653 !important;
}

/* ================= ALERTS ================= */

.stAlert {
    border-radius: 12px;
}

/* ================= FILE UPLOADER ================= */

[data-testid="stFileUploader"] {
    background: #151A30;
    border: 1px dashed #6551A0;
    border-radius: 13px;
    padding: 15px;
}

/* ================= FOOTER ================= */

.footer {
    text-align: center;
    color: #737C9E;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL
# =========================================================
MODEL_NAME = "Mariaelmrabet/distilbert-tweeteval-sentiment"

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_sentiment(text):

    tokenizer, model, device = load_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    predicted_class = int(
        torch.argmax(probabilities).item()
    )

    confidence = float(
        probabilities[predicted_class].item()
    )

    result = {
        "sentiment": LABELS[predicted_class],
        "confidence": confidence,
        "probabilities": {
            LABELS[i]: float(probabilities[i].item())
            for i in range(len(LABELS))
        }
    }

    return result


# =========================================================
# SAVE HISTORY
# =========================================================

def save_history(text, result):

    st.session_state.history.append({
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Text": text,
        "Sentiment": result["sentiment"],
        "Confidence": result["confidence"]
    })


# =========================================================
# HEADER COMPONENT
# =========================================================

def page_header(title, subtitle):

    st.markdown(
        f"""
        <div style="margin-bottom:25px;">
            <h1 style="font-size:32px;">{title}</h1>
            <p style="color:#929AB9;">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding:15px 5px 20px 5px;">
            <div style="font-size:34px;">🧠</div>
            <h2 style="margin:0;color:#FFFFFF;">
                SENTIMENT AI
            </h2>
            <p style="color:#9CA5C8;font-size:12px;">
                NLP INTELLIGENCE LAB
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    current_index = PAGES.index(st.session_state.page)

    selected_page = st.radio(
        "NAVIGATION",
        PAGES,
        index=current_index,
        key="navigation_radio"
    )

    if selected_page != st.session_state.page:
        st.session_state.page = selected_page
        st.rerun()

    st.divider()

    st.markdown("### ⚙️ SYSTEM")

    device_name = (
        "GPU Available"
        if torch.cuda.is_available()
        else "CPU Mode"
    )

    st.caption(f"🟢 Model: DistilBERT")
    st.caption(f"💻 Device: {device_name}")
    st.caption("📊 Classes: 3 Sentiments")

    st.divider()

    st.caption("SENTIMENT AI STUDIO")
    st.caption("Professional Edition")


# =========================================================
# BACK TO HOME
# =========================================================

if st.session_state.page != "Dashboard":

    if st.button("🏠 Back to Home", key="back_home"):
        go_to("Dashboard")
        st.rerun()

    st.divider()


# =========================================================
# DASHBOARD
# =========================================================

def dashboard_page():

    st.markdown(
        """
        <div class="hero">
            <h1>🧠 Sentiment AI Studio</h1>
            <p>
                Understand emotions. Discover opinions.
                Transform text into intelligent insights.
            </p>
            <p style="color:#24D5F5;font-size:13px;">
                POWERED BY DISTILBERT • DEEP LEARNING • NLP
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    history_count = len(st.session_state.history)

    batch_count = (
        len(st.session_state.batch_results)
        if st.session_state.batch_results is not None
        else 0
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="custom-card">
                <div class="card-title">TOTAL PREDICTIONS</div>
                <div class="card-value">{history_count}</div>
                <div class="card-description">
                    Individual analyses saved
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div class="custom-card">
                <div class="card-title">BATCH ANALYSES</div>
                <div class="card-value">{batch_count}</div>
                <div class="card-description">
                    Rows in the latest CSV analysis
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class="custom-card">
                <div class="card-title">AI MODEL</div>
                <div class="card-value">DistilBERT</div>
                <div class="card-description">
                    Transformer-based NLP model
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title">🚀 Explore the Lab</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="custom-card">
                <h3>🔍 Single Prediction</h3>
                <p class="small-muted">
                    Analyze a sentence and discover its sentiment.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Open Single Prediction →",
            key="dashboard_single",
            use_container_width=True
        ):
            go_to("Single Prediction")
            st.rerun()

    with col2:

        st.markdown(
            """
            <div class="custom-card">
                <h3>📂 Batch Testing</h3>
                <p class="small-muted">
                    Analyze multiple texts using a CSV file.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Open Batch Testing →",
            key="dashboard_batch",
            use_container_width=True
        ):
            go_to("Batch Testing")
            st.rerun()

    col3, col4 = st.columns(2)

    with col3:

        st.markdown(
            """
            <div class="custom-card">
                <h3>📊 Analytics</h3>
                <p class="small-muted">
                    Explore sentiment distributions and insights.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Open Analytics →",
            key="dashboard_analytics",
            use_container_width=True
        ):
            go_to("Analytics")
            st.rerun()

    with col4:

        st.markdown(
            """
            <div class="custom-card">
                <h3>🤖 Model Information</h3>
                <p class="small-muted">
                    Discover the architecture and performance.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Explore Model →",
            key="dashboard_model",
            use_container_width=True
        ):
            go_to("Model Information")
            st.rerun()

    st.markdown(
        '<div class="footer">Built with Python • Streamlit • PyTorch • Hugging Face</div>',
        unsafe_allow_html=True
    )


# =========================================================
# SINGLE PREDICTION
# =========================================================

def single_prediction_page():

    page_header(
        "🔍 Single Prediction",
        "Analyze one text and discover its emotional polarity."
    )

    st.markdown(
        '<div class="section-title">Enter your text</div>',
        unsafe_allow_html=True
    )

    user_text = st.text_area(
        "Text to analyze",
        placeholder="Write or paste your text here...",
        height=170,
        label_visibility="collapsed"
    )

    col1, col2 = st.columns([1, 4])

    with col1:

        analyze = st.button(
            "✨ Analyze Text",
            use_container_width=True
        )

    with col2:

        if st.button(
            "Clear",
            use_container_width=True
        ):
            st.session_state.single_result = None
            st.rerun()

    if analyze:

        if not user_text.strip():

            st.warning("Please enter some text first.")

        else:

            try:

                with st.spinner("AI is analyzing your text..."):

                    result = predict_sentiment(user_text)

                st.session_state.single_result = {
                    "text": user_text,
                    "result": result
                }

                save_history(user_text, result)

            except Exception as e:

                st.error(f"Prediction error: {e}")

    if st.session_state.single_result is not None:

        data = st.session_state.single_result
        result = data["result"]

        sentiment = result["sentiment"]
        confidence = result["confidence"]

        color = COLORS[sentiment]

        st.divider()

        st.markdown(
            '<div class="section-title">🎯 Analysis Result</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="custom-card">
                <div class="card-title">PREDICTED SENTIMENT</div>
                <div style="
                    color:{color};
                    font-size:34px;
                    font-weight:900;
                ">
                    {sentiment}
                </div>
                <div class="card-description">
                    Confidence: {confidence:.2%}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(confidence)

        st.markdown("### 📊 Class Probabilities")

        probability_df = pd.DataFrame({
            "Sentiment": list(result["probabilities"].keys()),
            "Probability": list(result["probabilities"].values())
        })

        fig = px.bar(
            probability_df,
            x="Sentiment",
            y="Probability",
            color="Sentiment",
            color_discrete_map=COLORS,
            text=probability_df["Probability"].map(
                lambda x: f"{x:.1%}"
            )
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(range=[0, 1]),
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)


# =========================================================
# BATCH TESTING
# =========================================================

def batch_testing_page():

    page_header(
        "📂 Batch Testing",
        "Upload a CSV file to analyze multiple texts automatically."
    )

    st.info(
        "Your CSV file must contain a column named 'text'."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.markdown("### 📄 Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            if "text" not in df.columns:

                st.error(
                    "The CSV file must contain a column named 'text'."
                )

            else:

                if st.button(
                    "🚀 Analyze Dataset",
                    use_container_width=True
                ):

                    results = []

                    progress = st.progress(0)
                    status = st.empty()

                    texts = df["text"].fillna("").astype(str).tolist()

                    try:

                        for i, text in enumerate(texts):

                            if text.strip():

                                result = predict_sentiment(text)

                                results.append({
                                    "Text": text,
                                    "Sentiment": result["sentiment"],
                                    "Confidence": result["confidence"]
                                })

                            else:

                                results.append({
                                    "Text": text,
                                    "Sentiment": "Empty",
                                    "Confidence": 0.0
                                })

                            progress.progress(
                                (i + 1) / len(texts)
                            )

                            status.text(
                                f"Processing {i + 1} / {len(texts)}"
                            )

                        results_df = pd.DataFrame(results)

                        st.session_state.batch_results = results_df

                        st.success(
                            f"Successfully analyzed {len(results_df)} rows!"
                        )

                    except Exception as e:

                        st.error(f"Batch analysis error: {e}")

        except Exception as e:

            st.error(f"Could not read CSV file: {e}")

    if st.session_state.batch_results is not None:

        results_df = st.session_state.batch_results

        st.divider()

        st.markdown("### 📊 Batch Results")

        st.dataframe(
            results_df,
            use_container_width=True
        )

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Results CSV",
            data=csv_data,
            file_name="sentiment_results.csv",
            mime="text/csv"
        )


# =========================================================
# ANALYTICS
# =========================================================

def analytics_page():

    page_header(
        "📊 Analytics Dashboard",
        "Visualize the sentiment distribution of your analyzed texts."
    )

    if st.session_state.batch_results is None:

        st.info(
            "Run a Batch Testing analysis first to visualize dataset analytics."
        )

        if st.button("Go to Batch Testing →"):
            go_to("Batch Testing")
            st.rerun()

        return

    df = st.session_state.batch_results.copy()

    df = df[df["Sentiment"].isin(
        ["Negative", "Neutral", "Positive"]
    )]

    if df.empty:

        st.warning("No valid predictions available.")
        return

    counts = df["Sentiment"].value_counts()

    total = len(df)

    positive = int(counts.get("Positive", 0))
    neutral = int(counts.get("Neutral", 0))
    negative = int(counts.get("Negative", 0))

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Texts", total)
    c2.metric("Positive", positive)
    c3.metric("Neutral", neutral)
    c4.metric("Negative", negative)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🍩 Sentiment Distribution")

        fig = px.pie(
            names=counts.index,
            values=counts.values,
            hole=0.55,
            color=counts.index,
            color_discrete_map=COLORS
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=True
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.markdown("### 📈 Sentiment Percentages")

        percentage_df = pd.DataFrame({
            "Sentiment": counts.index,
            "Percentage": counts.values / total * 100
        })

        fig = px.bar(
            percentage_df,
            x="Sentiment",
            y="Percentage",
            color="Sentiment",
            color_discrete_map=COLORS,
            text=percentage_df["Percentage"].map(
                lambda x: f"{x:.1f}%"
            )
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("### 🔎 Confidence Analysis")

    fig = px.histogram(
        df,
        x="Confidence",
        color="Sentiment",
        color_discrete_map=COLORS,
        nbins=20,
        barmode="overlay"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# MODEL INFORMATION
# =========================================================

def model_information_page():

    page_header(
        "🤖 Model Information",
        "Technical overview of the AI model powering this application."
    )

    st.markdown(
        """
        <div class="custom-card">
            <h2>DistilBERT</h2>
            <p class="small-muted">
                A lightweight Transformer architecture designed
                for natural language understanding.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### ⚙️ Architecture")

    col1, col2, col3 = st.columns(3)

    col1.metric("Model", "DistilBERT")
    col2.metric("Task", "3-Class Classification")
    col3.metric("Framework", "PyTorch")

    st.markdown("### 🏷️ Sentiment Classes")

    class_df = pd.DataFrame({
        "Label ID": [0, 1, 2],
        "Class": ["Negative", "Neutral", "Positive"],
        "Description": [
            "Expresses a negative opinion or emotion",
            "Expresses a neutral or factual opinion",
            "Expresses a positive opinion or emotion"
        ]
    })

    st.dataframe(
        class_df,
        hide_index=True,
        use_container_width=True
    )

    st.markdown("### 📈 Model Evaluation")

    st.caption(
        "Reported evaluation results on your test dataset."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", "68.37%")
    c2.metric("Precision", "68.95%")
    c3.metric("Recall", "66.46%")
    c4.metric("Macro F1", "67.40%")

    st.markdown("### 🧪 Prediction Pipeline")

    st.code(
        """
Input Text
    ↓
Tokenization
    ↓
DistilBERT
    ↓
Classification Layer
    ↓
Softmax
    ↓
Negative / Neutral / Positive
        """,
        language="text"
    )

    st.warning(
        "The evaluation metrics shown above are the previously reported "
        "test results, not a live evaluation performed by this application."
    )


# =========================================================
# HISTORY
# =========================================================

def history_page():

    page_header(
        "🕘 Prediction History",
        "Review your previous individual sentiment predictions."
    )

    history = st.session_state.history

    if not history:

        st.info(
            "No prediction history yet. Start by analyzing some text."
        )

        if st.button("Start Analyzing →"):
            go_to("Single Prediction")
            st.rerun()

        return

    history_df = pd.DataFrame(history)

    c1, c2 = st.columns(2)

    c1.metric("Total Predictions", len(history_df))

    c2.metric(
        "Positive Predictions",
        int((history_df["Sentiment"] == "Positive").sum())
    )

    st.dataframe(
        history_df.iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

    csv_data = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Export History",
        data=csv_data,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    if st.button("🗑️ Clear History"):

        st.session_state.history = []
        st.success("History cleared.")
        st.rerun()


# =========================================================
# MAIN ROUTER
# =========================================================

page = st.session_state.page

if page == "Dashboard":
    dashboard_page()

elif page == "Single Prediction":
    single_prediction_page()

elif page == "Batch Testing":
    batch_testing_page()

elif page == "Analytics":
    analytics_page()

elif page == "Model Information":
    model_information_page()

elif page == "History":
    history_page()
