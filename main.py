from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import pandas as pd
import re
from textblob import TextBlob
from summa.summarizer import summarize
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import os
from io import BytesIO

# Initialize app
app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Mount static folder
app.mount("/static", StaticFiles(directory="static"), name="static")

# Ensure directories exist
for folder in ["uploads", "static"]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# ------------------- Analysis Functions -------------------

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text.strip()

def analyze_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.05:
        return "Positive"
    elif polarity < -0.05:
        return "Negative"
    else:
        return "Neutral"

def generate_summary(text):
    try:
        return summarize(text) if len(text.split()) > 10 else text
    except:
        return text

def extract_keywords(text):
    tfidf = TfidfVectorizer(stop_words='english', max_features=10)
    tfidf.fit([text])
    return list(tfidf.get_feature_names_out())

def create_wordcloud(text):
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    filepath = "static/wordcloud.png"
    wordcloud.to_file(filepath)
    return filepath

def create_sentiment_chart(df):
    sentiment_counts = df['sentiment'].value_counts()
    plt.figure(figsize=(6,4))
    plt.bar(sentiment_counts.index, sentiment_counts.values, color=['green','red','gray'])
    plt.title("Sentiment Distribution")
    plt.tight_layout()
    chart_path = "static/sentiment_chart.png"
    plt.savefig(chart_path)
    plt.close()
    return chart_path

# ------------------- Routes -------------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "table": None, "wc": None, "chart": None})

@app.post("/analyze", response_class=HTMLResponse)
async def analyze(request: Request, file: UploadFile = File(...)):
    contents = await file.read()
    df = pd.read_csv(BytesIO(contents))

    # Expect column 'comment'
    df['clean_comment'] = df['comment'].apply(preprocess)
    df['sentiment'] = df['clean_comment'].apply(analyze_sentiment)
    df['summary'] = df['clean_comment'].apply(generate_summary)
    df['keywords'] = df['clean_comment'].apply(lambda x: ", ".join(extract_keywords(x)))

    all_text = " ".join(df['clean_comment'].tolist())
    wc_path = create_wordcloud(all_text)
    chart_path = create_sentiment_chart(df)

    table_html = df.to_html(classes='table table-bordered', index=False)

    return templates.TemplateResponse("index.html", {"request": request, "table": table_html, "wc": wc_path, "chart": chart_path})