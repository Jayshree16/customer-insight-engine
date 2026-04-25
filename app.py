import streamlit as st

st.set_page_config(
    page_title="Customer Insight Engine",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🚀 Customer Insight Engine")

st.markdown("""
### Welcome to the Customer Insight Engine!

This industry-level application empowers e-commerce teams to rapidly derive actionable business intelligence from product reviews. 
It combines data analytics with generative AI to offer a comprehensive look at customer sentiment.

#### Features:
- 📊 **Dashboard:** View interactive exploratory data analysis (EDA) charts.
- 💬 **AI Chat:** Query your review dataset directly using a LangChain & Gemini-powered RAG agent.
- 🗃️ **Data Explorer:** Drill down into the raw cleaned data.

👈 **Select a page from the sidebar to begin exploring.**
""")

st.info("Ensure you have run the data pipeline scripts in `scripts/` before using the dashboard.")
