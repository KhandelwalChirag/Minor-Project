import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from pathlib import Path
from tqdm import tqdm 

MODEL_NAME = "ProsusAI/finbert"
DATA_DIR = Path("data")
NEWS_FILE = DATA_DIR / "msft_news.csv"
OUTPUT_FILE = DATA_DIR / "msft_daily_sentiment.csv"
BATCH_SIZE = 25 # Process 25 headlines in a batch

def clean_finviz_dates(df):
    
    # Split the date and time. The first part is the date, or just the time.
    date_part = df['date_raw'].str.split(' ').str[0]
    
    clean_date = pd.to_datetime(date_part, format='%b-%d-%y', errors='coerce')
    
    df['Date'] = clean_date.ffill()
    df['Date'] = pd.to_datetime(df['Date'])
    return df

def get_sentiment_scores(headlines, tokenizer, model):
    scores = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(headlines), BATCH_SIZE), desc="Analyzing Sentiment"):
            batch = headlines[i : i + BATCH_SIZE]
            
            inputs = tokenizer(batch, padding=True, truncation=True, 
                               max_length=512, return_tensors="pt")
            
            outputs = model(**inputs)
            
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            positive_probs = probabilities[:, 0]
            negative_probs = probabilities[:, 1]
            
            batch_scores = (positive_probs - negative_probs).tolist()
            scores.extend(batch_scores)
            
    return scores

def process_headlines():
    
    if not NEWS_FILE.exists():
        print(f"Error: News file not found at {NEWS_FILE}")
        print("Please run get_news_data.py first.")
        return

    print("Loading pre-trained FinBERT model and tokenizer...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    
    print("Model loaded.")

    print(f"Loading headlines from {NEWS_FILE}...")
    df = pd.read_csv(NEWS_FILE)
    
    df = clean_finviz_dates(df)
    
    df.dropna(subset=['headline'], inplace=True)
    headlines_list = df['headline'].tolist()
    
    if not headlines_list:
        print("No headlines found after cleaning.")
        return

    df['sentiment_score'] = get_sentiment_scores(headlines_list, tokenizer, model)
    
    print("Aggregating sentiment by day...")
    daily_sentiment = df.groupby('Date')['sentiment_score'].mean().reset_index()
    daily_sentiment.columns = ['Date', 'daily_sentiment_score']
    
    daily_sentiment.to_csv(OUTPUT_FILE, index=False)
    print(f"Successfully saved daily sentiment to {OUTPUT_FILE}")
    print("\n--- Daily Sentiment (Tail) ---")
    print(daily_sentiment.tail())
    print("------------------------------")

if __name__ == "__main__":
    process_headlines()