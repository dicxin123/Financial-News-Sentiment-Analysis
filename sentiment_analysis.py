import feedparser
import requests
from bs4 import BeautifulSoup
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from urllib.parse import quote
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
from datetime import datetime, timezone, timedelta

# ── FinBERT setup ──────────────────────────────────────────────────────────────
print("Loading FinBERT model...")
finbert_model = AutoModelForSequenceClassification.from_pretrained("yiyanghkust/finbert-tone")
finbert_tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")
labels = ['Positive', 'Negative', 'Neutral']
print("FinBERT model loaded.\n")

# ── Queries ────────────────────────────────────────────────────────────────────
QUERIES = [
 # Direct strikes & attacks
    "US airstrike Iran 2025",
    "Iran missile attack US base 2025",
    "US Iran war latest",
    "US Iran military operation 2025",
    "Trump Iran bombing",

    # Nuclear angle (main trigger)
    "US strike Iran nuclear facility",
    "Iran Fordow Natanz attack",
    "Iran nuclear site bombed",
    "Iran nuclear retaliation",

    # Naval & Hormuz
    "US Navy Iran Strait Hormuz",
    "Iran attack US warship",
    "Strait Hormuz blockade 2025",

    # Proxy & regional spillover
    "Hezbollah Iran US war",
    "Houthi Iran US attack",
    "Iraq Syria US Iran strike",
    "Iran proxy war escalation",

    # Retaliation & escalation
    "Iran retaliation US attack",
    "Iran ballistic missile launch",
    "US Iran escalation 2025",
    "Middle East war escalation oil",

    # Oil impact specifically
    "Iran war oil price surge",
    "oil supply disruption Iran attack",
    "crude oil spike Iran conflict",
    "Brent WTI Iran war"
]
NUM_ARTICLES_PER_QUERY = 15


# ── Fetching ───────────────────────────────────────────────────────────────────
def fetch_news(query, num_articles=10):
    rss_url = f"https://news.google.com/rss/search?q={quote(query)}"
    feed = feedparser.parse(rss_url)

    cutoff = datetime.now(timezone.utc) - timedelta(hours=8)
    articles = []

    for item in feed.entries[:num_articles]:
        # Parse published time
        published_dt = datetime(*item.published_parsed[:6], tzinfo=timezone.utc)

        # Skip articles older than 8 hours
        if published_dt < cutoff:
            continue

        content = fetch_article_content(item.link)
        articles.append({
            "title": item.title,
            "link": item.link,
            "published": item.published,
            "published_dt": published_dt,
            "content": content
        })

    return articles

def fetch_article_content(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        paragraphs = soup.find_all('p')
        return ' '.join([p.get_text() for p in paragraphs]).strip()
    except requests.RequestException:
        return ""


def deduplicate(articles):
    seen = set()
    unique = []
    for article in articles:
        if article['link'] not in seen:
            seen.add(article['link'])
            unique.append(article)
    return unique


# ── Sentiment Analysis (FinBERT with chunking) ─────────────────────────────────
def analyze_sentiment(text):
    if not text.strip():
        return 0.0, 'Neutral'

    tokens = finbert_tokenizer.encode(text, truncation=False)
    chunks = [tokens[i:i+512] for i in range(0, len(tokens), 512)]

    all_probs = []
    for chunk in chunks:
        decoded = finbert_tokenizer.decode(chunk, skip_special_tokens=True)
        inputs = finbert_tokenizer(decoded, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = finbert_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).numpy()[0]
        all_probs.append(probs)

    avg_probs = np.mean(all_probs, axis=0)
    max_index = np.argmax(avg_probs)
    return float(avg_probs[max_index]), labels[max_index]


def get_article_sentiment(article):
    title_conf, title_sent = analyze_sentiment(article['title'])

    # Only analyze content if it was successfully retrieved
    if article['content']:
        content_conf, content_sent = analyze_sentiment(article['content'])
    else:
        content_conf, content_sent = title_conf, title_sent

    sentiment_map = {'Positive': 1, 'Neutral': 0, 'Negative': -1}
    score = (0.4 * sentiment_map[title_sent]) + (0.6 * sentiment_map[content_sent])

    if score > 0.1:
        return title_conf, 'Positive'
    elif score < -0.1:
        return title_conf, 'Negative'
    return title_conf, 'Neutral'


# ── Summary ────────────────────────────────────────────────────────────────────
def summarize_sentiments(articles):
    counts  = {'Positive': 0, 'Negative': 0, 'Neutral': 0}
    weights = {'Positive': 0.0, 'Negative': 0.0, 'Neutral': 0.0}

    for article in articles:
        conf, sentiment = get_article_sentiment(article)
        counts[sentiment] += 1
        weights[sentiment] += conf

    total = len(articles)
    total_weight = sum(weights.values())

    print("\n" + "="*45)
    print("         MARKET SENTIMENT SUMMARY")
    print("="*45)
    print(f"Total articles analyzed: {total}\n")

    for sentiment in ['Positive', 'Neutral', 'Negative']:
        count = counts[sentiment]
        count_pct  = (count / total) * 100 if total else 0
        weight_pct = (weights[sentiment] / total_weight) * 100 if total_weight else 0
        bar = "█" * int(weight_pct / 5)
        print(f"{sentiment:<10} {bar:<20} {count:>3} articles ({count_pct:.1f}%) | Weighted: {weight_pct:.1f}%")

    print("="*45)
    dominant = max(counts, key=counts.get)
    print(f"\n>>> Overall Market Sentiment: {dominant.upper()}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    all_articles = []

    # Fetch
    for query in QUERIES:
        try:
            print(f"Fetching: '{query}'...")
            articles = fetch_news(query, NUM_ARTICLES_PER_QUERY)
            all_articles.extend(articles)
        except Exception as e:
            print(f"  [ERROR] Failed to fetch '{query}': {e}")
            continue

    # Deduplicate
    all_articles = deduplicate(all_articles)
    print(f"\nUnique articles after deduplication: {len(all_articles)}\n")

    # Print each article with sentiment
    print("="*45)
    print("           ARTICLE SENTIMENT BREAKDOWN")
    print("="*45)
    for idx, article in enumerate(all_articles, 1):
        conf, sentiment = get_article_sentiment(article)
        print(f"[{idx:>3}] {article['title']}")
        print(f"       Published : {article['published']}")
        print(f"       Sentiment : {sentiment} (Confidence: {conf:.2f})")
        print(f"       Link      : {article['link']}\n")

    # Final summary
    summarize_sentiments(all_articles)


if __name__ == "__main__":
    main()

