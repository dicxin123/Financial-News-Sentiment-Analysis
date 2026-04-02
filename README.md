# Financial-News-Sentiment-Analysis
How It Works — Step by Step
Step 1: Fetch News
It searches Google News RSS using multiple keyword queries like "US Iran war oil prices" or "Strait of Hormuz oil". For each query it pulls up to 15 recent articles, collecting the title, link, publish date, and full article content.
Step 2: Deduplicate
Since multiple queries often return the same article, it removes duplicates by checking the article URL — so the same news piece isn't counted twice and skewing the results.
Step 3: Analyze Sentiment with FinBERT
Each article is passed through FinBERT, an AI model specifically trained on financial news text. It reads the article and classifies it as:

✅ Positive — bullish, optimistic, de-escalation news
❌ Negative — bearish, alarming, escalation news
➖ Neutral — factual, no strong market signal

It analyzes both the title (40%) and the full article content (60%) and blends them together for a more accurate result.
Step 4: Summarize
At the end it prints a full breakdown showing how many articles were positive, negative, or neutral — with a confidence-weighted percentage and a visual bar chart — giving you an at-a-glance read of the overall market mood.

Real World Use Case
For example, if you run it during a period of heavy US-Iran tensions, you might get:
Positive   ███                   10 articles (13%) 
Neutral    █████                 20 articles (26%)
Negative   ████████████          47 articles (61%)

>>> Overall Market Sentiment: NEGATIVE
This tells you the news is overwhelmingly negative, which typically signals oil prices are likely rising due to supply fear and geopolitical risk — useful for traders, analysts, or anyone tracking the market.

The Key Technology — FinBERT
The heart of the program is FinBERT, which is what separates it from a basic sentiment tool. A general sentiment model trained on Twitter or movie reviews would read "oil prices explode higher" as negative (because "explode" sounds bad). FinBERT understands financial language and correctly reads it as positive for oil investors. This domain-specific understanding makes the sentiment results far more reliable for financial use cases.
<img width="1122" height="422" alt="sentimentanalysis" src="https://github.com/user-attachments/assets/10132d86-6d8c-4dc4-955f-31b7835d4617" />
