import requests
from bs4 import BeautifulSoup
import pandas as pd
from pathlib import Path
import time

# Configuration 

TICKER = 'AAPL'
DATA_DIR = Path("data")

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/108.0.0.0 Safari/537.36'
}

def download_news_data():
    
    print(f"Starting news headline scrape for {TICKER}...")
    
    url = f"https://finviz.com/quote.ashx?t={TICKER}&p=d"
    
    try:
        response = requests.get(url, headers=HEADERS)
        response.raise_for_status() 
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        news_table = soup.find(id='news-table')
        
        if news_table is None:
            print("Could not find the news table. Page structure may have changed.")
            return

        headlines_data = []
        
        for row in news_table.find_all('tr'):
            date_cell = row.find('td')
            headline_cell = row.find('a', class_='tab-link-news')
            
            if date_cell and headline_cell:
                date_text = date_cell.get_text(strip=True)
                headline_text = headline_cell.get_text(strip=True)
                headlines_data.append({'date_raw': date_text, 'headline': headline_text})
        
        if not headlines_data:
            print("No headlines found.")
            return

        df = pd.DataFrame(headlines_data)
        
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        
        file_path = DATA_DIR / f"{TICKER.lower()}_news.csv"
        df.to_csv(file_path, index=False)
        
        print(f"Successfully saved {len(df)} headlines to {file_path}")

    except requests.exceptions.HTTPError as e:
        print(f"HTTP Error: {e}")
    except requests.exceptions.RequestException as e:
        print(f"Request Error: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    download_news_data()
    time.sleep(1)