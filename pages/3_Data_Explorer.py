import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Data Explorer - Customer Insight Engine", page_icon="🗃️", layout="wide")

st.title("🗃️ Data Explorer")

@st.cache_data
def load_data():
    data_path = os.path.join("data", "processed", "cleaned_reviews.csv")
    if not os.path.exists(data_path):
        return None
    return pd.read_csv(data_path)

df = load_data()

if df is not None:
    st.markdown("Use this interface to explore the raw cleaned reviews data.")
    
    # Filters
    st.sidebar.header("Filters")
    
    # Product filter
    products = ["All"] + list(df['product_name'].unique())
    selected_product = st.sidebar.selectbox("Product Name", products)
    
    # Rating filter
    min_rating, max_rating = st.sidebar.slider("Rating Range", 1, 5, (1, 5))
    
    # Sentiment filter
    sentiments = ["All"] + list(df['sentiment_label'].unique())
    selected_sentiment = st.sidebar.selectbox("Sentiment", sentiments)
    
    # Apply filters
    filtered_df = df.copy()
    
    if selected_product != "All":
        filtered_df = filtered_df[filtered_df['product_name'] == selected_product]
        
    filtered_df = filtered_df[(filtered_df['rating'] >= min_rating) & (filtered_df['rating'] <= max_rating)]
    
    if selected_sentiment != "All":
        filtered_df = filtered_df[filtered_df['sentiment_label'] == selected_sentiment]
        
    st.subheader(f"Showing {len(filtered_df)} of {len(df)} Reviews")
    
    # Display dataframe
    st.dataframe(filtered_df, use_container_width=True, height=600)
    
    # Download button
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Filtered Data as CSV",
        data=csv,
        file_name='filtered_reviews.csv',
        mime='text/csv',
    )
    
else:
    st.error("Processed data not found! Please run the data cleaning pipeline.")
