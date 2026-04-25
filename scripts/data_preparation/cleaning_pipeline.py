import os
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

def download_nltk_data():
    try:
        nltk.data.find('sentiment/vader_lexicon.zip')
    except LookupError:
        print("Downloading VADER lexicon...")
        nltk.download('vader_lexicon')

def clean_data(input_path, output_path):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path, engine='python', on_bad_lines='skip')
    initial_shape = df.shape
    
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    
    # Rename columns to match expected schema
    df.rename(columns={
        'Review Title': 'title',
        'Review Text': 'body',
        'Review Date': 'date'
    }, inplace=True)
    
    # Handle null values
    df.fillna({'title': '', 'body': ''}, inplace=True)
    
    # Extract numeric rating from string (e.g., "Rated 1 out of 5 stars")
    if 'Rating' in df.columns:
        df['rating'] = df['Rating'].str.extract(r'(\d+)').astype(float)
    
    df.dropna(subset=['rating', 'date'], inplace=True)
    
    # Add dummy product name since this dataset seems to be reviews of Amazon itself
    df['product_name'] = 'Amazon Services'
    
    # Text normalization
    df['combined_text'] = df['title'] + ". " + df['body']
    
    # Feature engineering
    df['review_length'] = df['combined_text'].apply(len)
    df['word_count'] = df['combined_text'].apply(lambda x: len(str(x).split()))
    
    # Sentiment Analysis using VADER
    download_nltk_data()
    analyzer = SentimentIntensityAnalyzer()
    
    def get_sentiment(text):
        scores = analyzer.polarity_scores(str(text))
        compound = scores['compound']
        if compound >= 0.05:
            return 'positive'
        elif compound <= -0.05:
            return 'negative'
        else:
            return 'neutral'
            
    def get_sentiment_score(text):
        return analyzer.polarity_scores(str(text))['compound']
        
    print("Calculating sentiment scores...")
    df['sentiment_score'] = df['combined_text'].apply(get_sentiment_score)
    df['sentiment_label'] = df['combined_text'].apply(get_sentiment)
    
    # Save cleaned data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Data cleaning complete!")
    print(f"Initial rows: {initial_shape[0]}")
    print(f"Final rows: {df.shape[0]}")
    print(f"Saved cleaned data to {output_path}")

if __name__ == "__main__":
    input_file = os.path.join("data", "amazon_reviews.csv")
    output_file = os.path.join("data", "processed", "cleaned_reviews.csv")
    
    if not os.path.exists(input_file):
        print(f"Error: Could not find {input_file}. Please ensure the Kaggle dataset is downloaded.")
    else:
        clean_data(input_file, output_file)
