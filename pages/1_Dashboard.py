import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Dashboard - Customer Insight Engine", page_icon="📊", layout="wide")

st.title("📊 Customer Sentiment Dashboard")

# Load KPIs
@st.cache_data
def load_kpis():
    data_path = os.path.join("data", "processed", "cleaned_reviews.csv")
    if not os.path.exists(data_path):
        return None
    return pd.read_csv(data_path)

df = load_kpis()

if df is not None:
    # Display KPIs
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="Total Reviews", value=len(df))
    with col2:
        st.metric(label="Average Rating", value=f"{df['rating'].mean():.2f}")
    with col3:
        st.metric(label="Positive Sentiment %", value=f"{(len(df[df['sentiment_label'] == 'positive']) / len(df)) * 100:.1f}%")
    with col4:
        st.metric(label="Negative Sentiment %", value=f"{(len(df[df['sentiment_label'] == 'negative']) / len(df)) * 100:.1f}%")
        
    st.markdown("---")
    
    # Load and display HTML charts
    report_dir = os.path.join("reports", "figures")
    
    if os.path.exists(report_dir):
        st.subheader("Interactive Analytics")
        
        # Display Time Series chart full width
        try:
            with open(os.path.join(report_dir, "sentiment_over_time.html"), 'r', encoding='utf-8') as f:
                html_data = f.read()
                st.components.v1.html(html_data, height=450)
        except FileNotFoundError:
            st.warning("Sentiment over time chart not found. Please run the EDA script.")
            
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            try:
                with open(os.path.join(report_dir, "rating_distribution.html"), 'r', encoding='utf-8') as f:
                    html_data = f.read()
                    st.components.v1.html(html_data, height=450)
            except FileNotFoundError:
                st.warning("Rating distribution chart not found.")
                
            try:
                with open(os.path.join(report_dir, "avg_rating_product.html"), 'r', encoding='utf-8') as f:
                    html_data = f.read()
                    st.components.v1.html(html_data, height=450)
            except FileNotFoundError:
                st.warning("Average rating by product chart not found.")
                
        with col_chart2:
            try:
                with open(os.path.join(report_dir, "sentiment_distribution.html"), 'r', encoding='utf-8') as f:
                    html_data = f.read()
                    st.components.v1.html(html_data, height=450)
            except FileNotFoundError:
                st.warning("Sentiment distribution chart not found.")
                
            try:
                with open(os.path.join(report_dir, "length_vs_sentiment.html"), 'r', encoding='utf-8') as f:
                    html_data = f.read()
                    st.components.v1.html(html_data, height=450)
            except FileNotFoundError:
                st.warning("Length vs Sentiment chart not found.")
                
        st.markdown("---")
        st.subheader("Word Clouds (Common Themes)")
        
        col_wc1, col_wc2 = st.columns(2)
        with col_wc1:
            try:
                st.image(os.path.join(report_dir, "wordcloud_positive.png"), caption="Positive Reviews", use_container_width=True)
            except FileNotFoundError:
                st.warning("Positive word cloud not found.")
                
        with col_wc2:
            try:
                st.image(os.path.join(report_dir, "wordcloud_negative.png"), caption="Negative Reviews", use_container_width=True)
            except FileNotFoundError:
                st.warning("Negative word cloud not found.")
                
    else:
        st.warning("Charts not found. Please run scripts/analysis/eda_sentiment.py")
        
else:
    st.error("Processed data not found! Please run the data cleaning pipeline.")
