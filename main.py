import PyPDF2
import pandas as pd
import re
import nltk
import spacy
from nltk.corpus import stopwords
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import seaborn as sns

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
PDF_FILE = r"C:\Users\TSHILIDZI\PycharmProjects\pythonProject2\Copy of Umuzi XB1 Check in (Responses) - Form Responses 1.pdf"

# NLP Tools
nlp = spacy.load("en_core_web_sm")
STOPWORDS = set(stopwords.words("english"))
analyzer = SentimentIntensityAnalyzer()


# ---------------------------------------------------------
import re
import pandas as pd
import PyPDF2

PDF_FILE = r"C:\Users\TSHILIDZI\PycharmProjects\pythonProject2\Copy of Umuzi XB1 Check in (Responses) - Form Responses 1.pdf"

def extract_pdf_text(pdf_path):

    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text

raw = extract_pdf_text(PDF_FILE)

print("\n=== NEXT RAW TEXT (5000–10000 chars) ===")
print(raw[5000:10000])
print("\n=== END ===")

# 1️⃣ Find all timestamps (row boundaries)
timestamp_pattern = r"\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d{2}:\d{2}"

timestamps = re.findall(timestamp_pattern, raw)
splits = re.split(timestamp_pattern, raw)

# First split is header. Skip it.
splits = splits[1:]

rows = []

for i in range(len(timestamps)):
    ts = timestamps[i]
    chunk = splits[i].strip()

    # Split chunk into segments
    parts = chunk.split()

    # Student name = first word after timestamp
    student = parts[0]

    # Date = second word after timestamp
    date = parts[1]

    # Remaining text = win + loss
    text = " ".join(parts[2:])

    # Split win and loss using heuristic:
    loss_keywords = ["I ", "i ", "didn't", "didnt", "I’m", "I was", "however"]
    loss_index = None

    for kw in loss_keywords:
        idx = text.lower().find(kw.lower())
        if idx != -1:
            loss_index = idx
            break

    if loss_index:
        win = text[:loss_index].strip()
        loss = text[loss_index:].strip()
    else:
        win = text
        loss = ""

    rows.append({
        "Timestamp": ts,
        "Student": student,
        "Date": date,
        "Win": win,
        "Loss": loss
    })

df = pd.DataFrame(rows)

print("\n=== PARSED DATAFRAME ===")
print(df.head(10).to_string())
print("Rows extracted:", len(df))

print("\n=== DEBUG: DataFrame Columns ===")
print(df.columns)

print("\n=== DEBUG: First 5 rows ===")
print(df.head(5).to_string())

df.to_csv("checkin_cleaned.csv", index=False)
print("✔ Extracted rows:", len(df))
print(df.head())


# ---------------------------------------------------------
# STEP 3: CLEANING & LEMMATIZATION
# ---------------------------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def lemmatize(text):
    doc = nlp(text)
    return " ".join(token.lemma_ for token in doc if token.text not in STOPWORDS)


df["Win_clean"] = df["Win"].apply(clean_text)
df["Loss_clean"] = df["Loss"].apply(clean_text)

df["Win_lemma"] = df["Win_clean"].apply(lemmatize)
df["Loss_lemma"] = df["Loss_clean"].apply(lemmatize)

# ---------------------------------------------------------
# STEP 4: SENTIMENT
# ---------------------------------------------------------
df["Win_sentiment"] = df["Win_clean"].apply(lambda x: analyzer.polarity_scores(x)["compound"])
df["Loss_sentiment"] = df["Loss_clean"].apply(lambda x: analyzer.polarity_scores(x)["compound"])

print("\nSentiment:")
print("Avg Win sentiment:", df["Win_sentiment"].mean())
print("Avg Loss sentiment:", df["Loss_sentiment"].mean())


# ---------------------------------------------------------
# STEP 5: TOPIC MODELING
# ---------------------------------------------------------
def extract_topics(text_series, title, num_topics=4, num_words=8):
    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.9, min_df=2)
    X = vectorizer.fit_transform(text_series)
    nmf = NMF(n_components=num_topics, init="nndsvd", random_state=42)
    H = nmf.fit_transform(X)
    words = vectorizer.get_feature_names_out()

    print(f"\n📌 {title.upper()} TOPICS")
    for idx, topic in enumerate(nmf.components_):
        top_words = [words[i] for i in topic.argsort()[:-num_words - 1:-1]]
        print(f"Topic {idx + 1}: {top_words}")


extract_topics(df["Win_lemma"], "Win")
extract_topics(df["Loss_lemma"], "Loss")


# ---------------------------------------------------------
# STEP 6: WORDCLOUDS
# ---------------------------------------------------------
def make_wordcloud(series, title):
    text = " ".join(series)
    wc = WordCloud(background_color="white").generate(text)

    plt.figure(figsize=(10, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    plt.show()


make_wordcloud(df["Win_clean"], "Win Wordcloud")
make_wordcloud(df["Loss_clean"], "Loss Wordcloud")


# ---------------------------------------------------------
# STEP 7: TERM FREQUENCIES
# ---------------------------------------------------------
def plot_top_terms(series, title):
    vectorizer = CountVectorizer(stop_words="english")
    X = vectorizer.fit_transform(series)
    freqs = X.sum(axis=0).A1
    terms = vectorizer.get_feature_names_out()

    top = sorted(list(zip(terms, freqs)), key=lambda x: x[1], reverse=True)[:15]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=[x[1] for x in top], y=[x[0] for x in top])
    plt.title(title)
    plt.show()


plot_top_terms(df["Win_clean"], "Top Win Terms")
plot_top_terms(df["Loss_clean"], "Top Loss Terms")

print("\n🎉 NLP Pipeline Complete!")




