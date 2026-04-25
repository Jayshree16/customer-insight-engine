import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS

def generate_eda_reports(input_path, output_dir):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Rating Distribution
    print("Generating Rating Distribution chart...")
    rating_counts = df['rating'].value_counts().sort_index().reset_index()
    rating_counts.columns = ['Rating', 'Count']
    fig1 = px.bar(rating_counts, x='Rating', y='Count', title='Distribution of Product Ratings',
                 color='Rating', color_continuous_scale='Viridis')
    fig1.write_html(os.path.join(output_dir, "rating_distribution.html"))
    
    # 2. Sentiment Score Distribution
    print("Generating Sentiment Score chart...")
    fig2 = px.histogram(df, x='sentiment_score', title='Distribution of Sentiment Scores',
                       color='sentiment_label', nbins=50)
    fig2.write_html(os.path.join(output_dir, "sentiment_distribution.html"))
    
    # 3. Review Length vs Sentiment Score
    print("Generating Review Length vs Sentiment chart...")
    fig3 = px.scatter(df, x='review_length', y='sentiment_score', color='rating',
                     title='Review Length vs. Sentiment Score', opacity=0.6)
    fig3.write_html(os.path.join(output_dir, "length_vs_sentiment.html"))
    
    # 4. Average Rating by Product
    print("Generating Average Rating by Product chart...")
    prod_avg = df.groupby('product_name')['rating'].mean().reset_index().sort_values(by='rating', ascending=False)
    fig4 = px.bar(prod_avg, x='rating', y='product_name', orientation='h', 
                 title='Average Rating by Product', color='rating', color_continuous_scale='RdYlGn')
    fig4.write_html(os.path.join(output_dir, "avg_rating_product.html"))

    # 5. Sentiment Score Over Time
    print("Generating Sentiment Over Time chart...")
    # Convert date column to datetime, forcing errors to NaT
    df['date_parsed'] = pd.to_datetime(df['date'], errors='coerce')
    df_dates = df.dropna(subset=['date_parsed']).copy()
    
    if not df_dates.empty:
        # Create a year-month column string 'YYYY-MM'
        df_dates['year_month'] = df_dates['date_parsed'].dt.to_period('M').astype(str)
        # Group by year-month
        sentiment_trend = df_dates.groupby('year_month')['sentiment_score'].mean().reset_index()
        sentiment_trend = sentiment_trend.sort_values('year_month')
        
        fig5 = px.line(sentiment_trend, x='year_month', y='sentiment_score', 
                      title='Average Customer Sentiment Over Time', markers=True)
        # Style the line chart to be more vibrant
        fig5.update_traces(line_color='#00ffcc', line_width=3, marker=dict(size=8, color='white'))
        fig5.write_html(os.path.join(output_dir, "sentiment_over_time.html"))
    else:
        print("Warning: No valid dates found for time-series chart.")

    # 6. Word Clouds
    print("Generating Word Clouds...")
    stopwords = set(STOPWORDS)
    stopwords.update(['amazon', 'product', 'item', 'buy', 'bought', 'one', 'get', 'will', 'good', 'great', 'bad', 'really', 'much', 'even', 'got'])
    
    pos_text = " ".join(review for review in df[df['sentiment_label'] == 'positive']['combined_text'].dropna())
    if pos_text:
        wordcloud_pos = WordCloud(width=800, height=400, background_color='#0E1117', colormap='Greens', stopwords=stopwords).generate(pos_text)
        plt.figure(figsize=(10, 5), facecolor='#0E1117')
        plt.imshow(wordcloud_pos, interpolation='bilinear')
        plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(os.path.join(output_dir, 'wordcloud_positive.png'), facecolor='#0E1117', bbox_inches='tight')
        plt.close()
        
    neg_text = " ".join(review for review in df[df['sentiment_label'] == 'negative']['combined_text'].dropna())
    if neg_text:
        wordcloud_neg = WordCloud(width=800, height=400, background_color='#0E1117', colormap='Reds', stopwords=stopwords).generate(neg_text)
        plt.figure(figsize=(10, 5), facecolor='#0E1117')
        plt.imshow(wordcloud_neg, interpolation='bilinear')
        plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(os.path.join(output_dir, 'wordcloud_negative.png'), facecolor='#0E1117', bbox_inches='tight')
        plt.close()

    print(f"All EDA reports successfully generated in {output_dir}")

if __name__ == "__main__":
    input_file = os.path.join("data", "processed", "cleaned_reviews.csv")
    output_directory = os.path.join("reports", "figures")
    
    if not os.path.exists(input_file):
        print(f"Error: Could not find {input_file}. Please run cleaning_pipeline.py first.")
    else:
        generate_eda_reports(input_file, output_directory)
