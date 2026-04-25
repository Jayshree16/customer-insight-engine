import os
import pandas as pd
import random
from datetime import datetime, timedelta

def generate_dummy_reviews(num_reviews=200):
    """
    Generates dummy e-commerce product reviews for demonstration purposes.
    Because scraping real e-commerce sites like Amazon without an API often 
    results in blocks/captchas, we use this for the initial pipeline build.
    You can replace the data/raw/scraped_reviews.csv with real Kaggle data.
    """
    products = [
        "Wireless Noise Cancelling Headphones",
        "Smart Fitness Watch",
        "Ergonomic Office Chair",
        "4K Ultra HD Smart TV",
        "Bluetooth Portable Speaker"
    ]
    
    positive_titles = ["Great product!", "Highly recommend", "Awesome purchase", "Exceeded expectations", "Worth the money"]
    neutral_titles = ["It's okay", "Decent", "Average", "Not bad, but could be better", "Does the job"]
    negative_titles = ["Disappointed", "Waste of money", "Terrible quality", "Do not buy", "Broke after a week"]
    
    positive_bodies = [
        "I absolutely love this. The battery life is amazing and the quality is top notch.",
        "Very satisfied with my purchase. It arrived quickly and works perfectly.",
        "Best purchase I've made this year. The build quality feels very premium."
    ]
    neutral_bodies = [
        "It's an alright product. Not the best I've used, but it gets the job done.",
        "The product is okay for the price. I wish the battery lasted a bit longer.",
        "Nothing special here. It works as advertised but doesn't blow me away."
    ]
    negative_bodies = [
        "Very disappointed. The item arrived broken and customer service was unhelpful.",
        "Do not waste your money on this. The quality is incredibly cheap.",
        "I regret buying this. It stopped working after just a few days of use."
    ]

    reviews = []
    
    for _ in range(num_reviews):
        product = random.choice(products)
        
        # Weighted rating to make it somewhat realistic
        rating = random.choices([1, 2, 3, 4, 5], weights=[0.1, 0.1, 0.15, 0.3, 0.35])[0]
        
        if rating >= 4:
            title = random.choice(positive_titles)
            body = random.choice(positive_bodies)
        elif rating == 3:
            title = random.choice(neutral_titles)
            body = random.choice(neutral_bodies)
        else:
            title = random.choice(negative_titles)
            body = random.choice(negative_bodies)
            
        date = datetime.now() - timedelta(days=random.randint(1, 365))
        verified = random.choice([True, False])
        
        reviews.append({
            "product_name": product,
            "rating": rating,
            "title": title,
            "body": body,
            "date": date.strftime("%Y-%m-%d"),
            "verified": verified
        })
        
    return pd.DataFrame(reviews)

if __name__ == "__main__":
    print("Generating dummy review data...")
    df = generate_dummy_reviews(500)
    
    # Ensure directory exists
    output_dir = os.path.join("data", "raw")
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, "scraped_reviews.csv")
    df.to_csv(output_path, index=False)
    print(f"Successfully generated {len(df)} reviews and saved to {output_path}")
