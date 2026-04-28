import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import preprocess_text

st.set_page_config(
    page_title="Social Media Sentiment Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #dff3ff 0%, #edf7ff 45%, #eaf3ff 100%);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.78);
    backdrop-filter: blur(16px);
}

.hero-card {
    background: rgba(255,255,255,0.82);
    border: 8px solid rgba(255,255,255,0.95);
    border-radius: 42px;
    padding: 35px;
    box-shadow: 0 25px 70px rgba(74, 144, 226, 0.25);
}

.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: 900;
    color: #1f2937;
    margin-bottom: 8px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #78909c;
    margin-bottom: 35px;
}

.glass-card {
    background: rgba(255,255,255,0.94);
    border-radius: 24px;
    padding: 24px;
    box-shadow: 0 15px 35px rgba(72, 128, 190, 0.18);
    border: 1px solid rgba(255,255,255,0.9);
    min-height: 145px;
}

.blue-card {
    background: linear-gradient(135deg, #5fa8ff, #3f7df1);
    color: white;
}

.kpi-label {
    font-size: 13px;
    color: #90a4ae;
    font-weight: 800;
    text-transform: uppercase;
}

.kpi-value {
    font-size: 38px;
    font-weight: 900;
    color: #263238;
    margin-top: 10px;
}

.kpi-sub {
    font-size: 14px;
    color: #7e9aa8;
    font-weight: 600;
}

.blue-card .kpi-label,
.blue-card .kpi-value,
.blue-card .kpi-sub {
    color: white;
}

.section-title {
    font-size: 30px;
    font-weight: 900;
    color: #263238;
    margin-top: 32px;
    margin-bottom: 18px;
}

.insight-card {
    background: rgba(255,255,255,0.94);
    border-radius: 22px;
    padding: 20px;
    box-shadow: 0 15px 35px rgba(72, 128, 190, 0.18);
    margin-bottom: 15px;
    border-left: 6px solid #5fa8ff;
    font-size: 16px;
    color: #455a64;
}

.social-bubble {
    position: fixed;
    background: white;
    width: 64px;
    height: 64px;
    border-radius: 50%;
    box-shadow: 0 12px 35px rgba(72, 128, 190, 0.25);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    z-index: 0;
}

.bubble-1 { top: 35px; left: 90px; }
.bubble-2 { top: 210px; right: 50px; }
.bubble-3 { bottom: 80px; left: 70px; }
.bubble-4 { bottom: 90px; right: 100px; }

.stPlotlyChart {
    background: rgba(255,255,255,0.94);
    border-radius: 24px;
    padding: 15px;
    box-shadow: 0 15px 35px rgba(72, 128, 190, 0.14);
}

div[data-testid="stDataFrame"] {
    background: white;
    border-radius: 20px;
    padding: 10px;
    box-shadow: 0 15px 35px rgba(72, 128, 190, 0.14);
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = joblib.load("models/sentiment_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer


def predict_dataframe(df, model, vectorizer):
    df["cleaned_comment"] = df["comment"].apply(preprocess_text)
    df["predicted_sentiment"] = model.predict(
        vectorizer.transform(df["cleaned_comment"])
    )
    return df


def create_kpi_card(label, value, subtext="", blue=False):
    card_class = "glass-card blue-card" if blue else "glass-card"

    st.markdown(
        f"""
        <div class="{card_class}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def generate_business_insights(df):
    total = len(df)
    sentiment_counts = df["predicted_sentiment"].value_counts()

    positive = sentiment_counts.get("Positive", 0)
    negative = sentiment_counts.get("Negative", 0)
    neutral = sentiment_counts.get("Neutral", 0)

    positive_pct = round((positive / total) * 100, 2) if total else 0
    negative_pct = round((negative / total) * 100, 2) if total else 0

    insights = []

    if positive_pct >= 50:
        insights.append("Overall brand sentiment is positive. Customers are mostly satisfied.")
    elif negative_pct >= 40:
        insights.append("Negative sentiment is high. The brand should quickly analyze complaints.")
    else:
        insights.append("Sentiment is mixed. The company should monitor both praise and complaints.")

    if "platform" in df.columns:
        platform_negative = (
            df[df["predicted_sentiment"] == "Negative"]
            .groupby("platform")
            .size()
            .sort_values(ascending=False)
        )

        if not platform_negative.empty:
            insights.append(f"Most negative feedback is coming from {platform_negative.index[0]}.")

    if "brand" in df.columns:
        brand_positive = (
            df[df["predicted_sentiment"] == "Positive"]
            .groupby("brand")
            .size()
            .sort_values(ascending=False)
        )

        if not brand_positive.empty:
            insights.append(f"{brand_positive.index[0]} has the strongest positive customer response.")

    if neutral > positive and neutral > negative:
        insights.append("Many comments are neutral, meaning users are discussing general updates or orders.")

    return insights


model, vectorizer = load_model()

st.markdown("""
<div class="social-bubble bubble-1">📘</div>
<div class="social-bubble bubble-2">📸</div>
<div class="social-bubble bubble-3">🐦</div>
<div class="social-bubble bubble-4">💬</div>
""", unsafe_allow_html=True)

st.sidebar.title("⚙️ Dashboard Controls")

input_option = st.sidebar.radio(
    "Choose Input Type",
    ["Use Sample Dataset", "Upload CSV", "Single Comment Prediction"]
)

st.sidebar.markdown("---")
st.sidebar.info("CSV must contain a column named: comment")

if input_option == "Use Sample Dataset":
    df = pd.read_csv("data/raw/social_media_comments.csv")
    df = predict_dataframe(df, model, vectorizer)

elif input_option == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        if "comment" not in df.columns:
            st.error("Uploaded CSV must contain a column named 'comment'.")
            st.stop()

        df = predict_dataframe(df, model, vectorizer)
    else:
        st.warning("Please upload a CSV file to continue.")
        st.stop()

else:
    st.markdown('<div class="hero-card">', unsafe_allow_html=True)

    st.markdown("""
    <div class="main-title">🔍 Single Comment Sentiment Prediction</div>
    <div class="subtitle">Enter any social media comment and analyze its sentiment instantly</div>
    """, unsafe_allow_html=True)

    user_text = st.text_area("Enter a social media comment:")

    if st.button("Analyze Sentiment"):
        if user_text.strip() == "":
            st.warning("Please enter a comment.")
        else:
            cleaned = preprocess_text(user_text)
            prediction = model.predict(vectorizer.transform([cleaned]))[0]

            if prediction == "Positive":
                st.success(f"😊 Predicted Sentiment: {prediction}")
            elif prediction == "Negative":
                st.error(f"😡 Predicted Sentiment: {prediction}")
            else:
                st.warning(f"😐 Predicted Sentiment: {prediction}")

    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()


if "platform" in df.columns:
    selected_platforms = st.sidebar.multiselect(
        "Filter by Platform",
        options=sorted(df["platform"].unique()),
        default=sorted(df["platform"].unique())
    )
    df = df[df["platform"].isin(selected_platforms)]

if "brand" in df.columns:
    selected_brands = st.sidebar.multiselect(
        "Filter by Brand",
        options=sorted(df["brand"].unique()),
        default=sorted(df["brand"].unique())
    )
    df = df[df["brand"].isin(selected_brands)]


st.markdown('<div class="hero-card">', unsafe_allow_html=True)

st.markdown("""
<div class="main-title">📊 Social Media Sentiment Analysis Dashboard</div>
<div class="subtitle">Analyze public opinions, customer emotions, complaints, and brand reputation using NLP and Machine Learning</div>
""", unsafe_allow_html=True)

total_comments = len(df)
positive_count = (df["predicted_sentiment"] == "Positive").sum()
negative_count = (df["predicted_sentiment"] == "Negative").sum()
neutral_count = (df["predicted_sentiment"] == "Neutral").sum()

col1, col2, col3, col4 = st.columns(4)

with col1:
    create_kpi_card("Total Comments", total_comments, "Comments analyzed", blue=True)

with col2:
    create_kpi_card("Positive", positive_count, "Happy customers")

with col3:
    create_kpi_card("Negative", negative_count, "Complaints detected")

with col4:
    create_kpi_card("Neutral", neutral_count, "General feedback")


st.markdown('<div class="section-title">📈 Sentiment Overview</div>', unsafe_allow_html=True)

sentiment_counts = df["predicted_sentiment"].value_counts().reset_index()
sentiment_counts.columns = ["Sentiment", "Count"]

col5, col6 = st.columns(2)

with col5:
    fig_pie = px.pie(
        sentiment_counts,
        names="Sentiment",
        values="Count",
        title="Sentiment Distribution",
        hole=0.45
    )
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title_font_size=20
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col6:
    fig_bar = px.bar(
        sentiment_counts,
        x="Sentiment",
        y="Count",
        title="Sentiment Count by Category",
        text="Count"
    )
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title_font_size=20
    )
    st.plotly_chart(fig_bar, use_container_width=True)


st.markdown('<div class="section-title">🏢 Platform and Brand Analysis</div>', unsafe_allow_html=True)

col7, col8 = st.columns(2)

if "platform" in df.columns:
    platform_sentiment = (
        df.groupby(["platform", "predicted_sentiment"])
        .size()
        .reset_index(name="count")
    )

    with col7:
        fig_platform = px.bar(
            platform_sentiment,
            x="platform",
            y="count",
            color="predicted_sentiment",
            barmode="group",
            title="Platform-wise Sentiment"
        )
        fig_platform.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title_font_size=20
        )
        st.plotly_chart(fig_platform, use_container_width=True)

if "brand" in df.columns:
    brand_sentiment = (
        df.groupby(["brand", "predicted_sentiment"])
        .size()
        .reset_index(name="count")
    )

    with col8:
        fig_brand = px.bar(
            brand_sentiment,
            x="brand",
            y="count",
            color="predicted_sentiment",
            barmode="group",
            title="Brand-wise Sentiment"
        )
        fig_brand.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title_font_size=20
        )
        st.plotly_chart(fig_brand, use_container_width=True)


if "date" in df.columns:
    st.markdown('<div class="section-title">📅 Sentiment Trend Over Time</div>', unsafe_allow_html=True)

    df["date"] = pd.to_datetime(df["date"])
    trend_data = (
        df.groupby(["date", "predicted_sentiment"])
        .size()
        .reset_index(name="count")
    )

    fig_trend = px.line(
        trend_data,
        x="date",
        y="count",
        color="predicted_sentiment",
        title="Daily Sentiment Trend",
        markers=True
    )
    fig_trend.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title_font_size=20
    )
    st.plotly_chart(fig_trend, use_container_width=True)


st.markdown('<div class="section-title">💡 Business Insights</div>', unsafe_allow_html=True)

for insight in generate_business_insights(df):
    st.markdown(
        f"""
        <div class="insight-card">
            💡 {insight}
        </div>
        """,
        unsafe_allow_html=True
    )


col9, col10 = st.columns(2)

with col9:
    st.markdown('<div class="section-title">🚨 Top Negative Comments</div>', unsafe_allow_html=True)
    negative_df = df[df["predicted_sentiment"] == "Negative"]

    if not negative_df.empty:
        columns_to_show = ["comment", "platform", "brand"] if {"platform", "brand"}.issubset(df.columns) else ["comment"]
        st.dataframe(negative_df[columns_to_show].head(10), use_container_width=True)
    else:
        st.info("No negative comments found.")

with col10:
    st.markdown('<div class="section-title">🌟 Top Positive Feedback</div>', unsafe_allow_html=True)
    positive_df = df[df["predicted_sentiment"] == "Positive"]

    if not positive_df.empty:
        columns_to_show = ["comment", "platform", "brand"] if {"platform", "brand"}.issubset(df.columns) else ["comment"]
        st.dataframe(positive_df[columns_to_show].head(10), use_container_width=True)
    else:
        st.info("No positive comments found.")


st.markdown('<div class="section-title">🧾 Complete Analyzed Comments</div>', unsafe_allow_html=True)

display_cols = ["comment", "predicted_sentiment"]

if "platform" in df.columns:
    display_cols.append("platform")

if "brand" in df.columns:
    display_cols.append("brand")

st.dataframe(df[display_cols].head(100), use_container_width=True)

st.download_button(
    label="📥 Download Predictions CSV",
    data=df.to_csv(index=False),
    file_name="sentiment_predictions.csv",
    mime="text/csv"
)

st.markdown("</div>", unsafe_allow_html=True)