print("=== PROGRAM STARTED ===")
import os
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Download VADER lexicon (only first time)
# nltk.download('vader_lexicon')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "tweets.csv")

# Load dataset
data = pd.read_csv(csv_path) 

# Initialize sentiment analyzer
sia = SentimentIntensityAnalyzer()
# Fuction to classify sentiment
def get_sentiment(text):
    score = sia.polarity_scores(text) ['compound']
    if score >=0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"
    
    # Apply sentiment analysis
    data['sentiment'] = data['tweet'].apply(get_sentiment)
    data = pd.read_csv(csv_path)
    print(data.columns)

    # Print results
    print("\nSentiment Analysis Result:\n")
    print(data.head(10))

    # SAVE OUTPUT
    output_path = os.path.join(BASE_DIR, "output.csv")
    data.to_csv(output_path, index=False)
    print(f"\nSaved result to: {output_path}")
    print("=== PROGRAM FINISHED ===")




