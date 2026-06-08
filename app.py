import streamlit as st
import subprocess
import pandas as pd
import os

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Cambodian News AI System",
    page_icon="📰",
    layout="wide"
)

st.title("📰 Cambodian News AI System Dashboard")
st.write("Scrape → Clean → Train → View News")

st.write("---")

# ---------------------------
# LOAD DATA
# ---------------------------
DATA_PATH = "data/news.csv"

def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

df = load_data()

# ---------------------------
# SIDEBAR MENU
# ---------------------------
menu = st.sidebar.radio(
    "Control Panel",
    [
        "🏠 Home",
        "📰 Scrape News",
        "🧹 Preprocess Data",
        "📊 Train Model",
        "📚 View News"
    ]
)

# ---------------------------
# HOME
# ---------------------------
if menu == "🏠 Home":
    st.header("Welcome 👋")

    st.info("This system controls your full news pipeline")

    col1, col2, col3 = st.columns(3)

    col1.metric("Scrapers", "5")
    col2.metric("Pipeline", "Active")
    col3.metric("Status", "Ready")

# ---------------------------
# SCRAPING
# ---------------------------
elif menu == "📰 Scrape News":
    st.header("Run Scrapers")

    st.write("This will collect news from all sources")

    if st.button("🚀 Start Scraping"):
        with st.spinner("Scraping news... please wait"):

            result = subprocess.run(
                ["python", "scripts/full_crawl.py"],
                capture_output=True,
                text=True
            )

        st.success("Scraping completed!")
        st.text(result.stdout)

# ---------------------------
# PREPROCESSING
# ---------------------------
elif menu == "🧹 Preprocess Data":
    st.header("Clean & Prepare Data")

    if st.button("🧹 Run Preprocessing"):
        with st.spinner("Cleaning data..."):

            result = subprocess.run(
                ["python", "scripts/build_corpus.py"],
                capture_output=True,
                text=True
            )

        st.success("Preprocessing completed!")
        st.text(result.stdout)

# ---------------------------
# TRAINING
# ---------------------------
elif menu == "📊 Train Model":
    st.header("Train AI Model")

    epochs = st.number_input("Epochs", 1, 10, 3)

    if st.button("🔥 Start Training"):
        with st.spinner("Training model... this may take time"):

            result = subprocess.run(
                ["python", "scripts/run_training_pipeline.py"],
                capture_output=True,
                text=True
            )

        st.success("Training completed!")
        st.text(result.stdout)

# ---------------------------
# VIEW NEWS
# ---------------------------
elif menu == "📚 View News":

    st.header("News Viewer")

    if df is None:
        st.error("No data found. Run scraping + preprocessing first.")
        st.stop()

    # Filters
    col1, col2 = st.columns(2)

    with col1:
        category = st.selectbox(
            "Select Category",
            ["All"] + sorted(df["category"].dropna().unique().tolist())
        )

    with col2:
        keyword = st.text_input("Search keyword")

    # Filter data
    filtered = df.copy()

    if category != "All":
        filtered = filtered[filtered["category"] == category]

    if keyword:
        filtered = filtered[
            filtered["title"].str.contains(keyword, case=False, na=False)
        ]

    # Metrics
    st.write("---")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total News", len(df))
    c2.metric("Filtered News", len(filtered))
    c3.metric("Categories", df["category"].nunique())

    st.write("---")

    # Show news
    st.subheader("📰 Articles")

    if len(filtered) == 0:
        st.warning("No news found")
    else:
        for _, row in filtered.iterrows():

            with st.container():
                st.markdown(f"### 📰 {row.get('title', 'No Title')}")
                st.write(row.get("content", "No content"))

                col1, col2 = st.columns(2)

                with col1:
                    st.caption(f"Category: {row.get('category', 'N/A')}")

                with col2:
                    if "source" in df.columns:
                        st.caption(f"Source: {row.get('source', 'Unknown')}")

                st.write("---")