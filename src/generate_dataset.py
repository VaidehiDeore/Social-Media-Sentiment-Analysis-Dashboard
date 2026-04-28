import pandas as pd
import random
from datetime import datetime, timedelta
import os

positive_comments = [
    "Amazing service and fast delivery",
    "I love this product so much",
    "Excellent customer support experience",
    "The app is very smooth and easy to use",
    "Great discounts and quick response",
    "Very happy with the quality",
    "Food was fresh and delivered on time",
    "Best shopping experience ever",
    "The new update is fantastic",
    "Highly satisfied with the service"
]

negative_comments = [
    "Worst delivery experience ever",
    "The app keeps crashing again and again",
    "Very poor customer service",
    "Product quality is disappointing",
    "Delivery was delayed and support was useless",
    "I hate this new update",
    "Payment failed but money was deducted",
    "Terrible experience with this brand",
    "The food was cold and late",
    "Very bad service and no response"
]

neutral_comments = [
    "I received my order today",
    "The product is available in black color",
    "Delivery is scheduled for tomorrow",
    "I checked the app update",
    "The package has been shipped",
    "Customer care called me today",
    "The item is listed on the website",
    "I placed an order yesterday",
    "The app has a new interface",
    "My subscription renews next week"
]

platforms = ["Twitter", "YouTube", "Instagram", "Facebook"]
brands = ["Amazon", "Flipkart", "Zomato", "Swiggy", "Netflix", "BankApp"]

def generate_dataset(rows=1200):
    data = []

    for i in range(rows):
        sentiment = random.choice(["Positive", "Negative", "Neutral"])

        if sentiment == "Positive":
            comment = random.choice(positive_comments)
        elif sentiment == "Negative":
            comment = random.choice(negative_comments)
        else:
            comment = random.choice(neutral_comments)

        platform = random.choice(platforms)
        brand = random.choice(brands)
        date = datetime.today() - timedelta(days=random.randint(0, 60))

        data.append({
            "comment_id": i + 1,
            "date": date.strftime("%Y-%m-%d"),
            "platform": platform,
            "brand": brand,
            "comment": comment,
            "likes": random.randint(0, 500),
            "shares": random.randint(0, 100),
            "sentiment": sentiment
        })

    df = pd.DataFrame(data)

    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/social_media_comments.csv", index=False)

    print("Synthetic dataset created successfully!")
    print("File saved at: data/raw/social_media_comments.csv")
    print(df.head())

if __name__ == "__main__":
    generate_dataset()