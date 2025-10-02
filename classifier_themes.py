# api_service.py
from fastapi import FastAPI, HTTPException
import pickle
import re
from collections import Counter
import pandas as pd

# === ЗАГРУЗКА ПРИ СТАРТЕ ===
print("Загрузка моделей...")
with open("sgd_multilabel_model.pkl", "rb") as f:
    topic_model = pickle.load(f)

with open("mlb.pkl", "rb") as f:
    mlb = pickle.load(f)

with open("themes.pkl", "rb") as f:
    THEMES = pickle.load(f)

from transformers import pipeline

sentiment_pipe = pipeline(
    "sentiment-analysis",
    model="cointegrated/rubert-tiny2",
    tokenizer="cointegrated/rubert-tiny2",
    return_all_scores=False
)


def get_sentiment_label(pred) -> str:
    label_map = {"LABEL_0": "негативный", "LABEL_1": "нейтральный", "LABEL_2": "позитивный"}
    return label_map.get(pred['label'], "neutral")


# === ВАША ФУНКЦИЯ ЛЕММАТИЗАЦИИ ===
# ЗАМЕНИТЕ НА СВОЮ!
def lemmatize_text(text: str) -> str:
    import pymorphy2
    morph = pymorphy2.MorphAnalyzer()
    words = text.split()
    lemmatized = []
    for word in words:
        clean_word = re.sub(r'[^\w]', '', word)
        if clean_word:
            lemma = morph.parse(clean_word)[0].normal_form
            lemmatized.append(lemma)
        else:
            lemmatized.append(word)
    return " ".join(lemmatized)


def preprocess_for_classifier(text: str) -> str:
    if not text:
        return ""
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = lemmatize_text(text)

    return text


def find_fragments_for_theme(full_text: str, theme_id: int, themes_dict: dict):
    _, keywords = themes_dict[theme_id]
    keywords_sorted = sorted(keywords, key=len, reverse=True)

    sentences_orig = re.split(r'[.!?]+', full_text)
    sentences_lemm = [lemmatize_text(s) for s in sentences_orig]

    fragments = []
    for sent_orig, sent_lemm in zip(sentences_orig, sentences_lemm):
        sent_lemm_low = sent_lemm.lower()
        for kw in keywords_sorted:
            if kw in sent_lemm_low:
                fragments.append(sent_orig.strip())
                break
    return fragments


def analyze_sentiment_by_topic(full_text: str, topic_ids: list):
    if not topic_ids:
        return {}

    result = {}
    for tid in topic_ids:
        fragments = find_fragments_for_theme(full_text, tid, THEMES)
        if not fragments:
            result[tid] = "neutral"
            continue

        sentiments = []
        for frag in fragments:
            if len(frag.split()) < 2:
                continue
            try:
                pred = sentiment_pipe(frag)[0]
                sentiments.append(get_sentiment_label(pred))
            except:
                sentiments.append("neutral")

        if sentiments:
            result[tid] = Counter(sentiments).most_common(1)[0][0]
        else:
            result[tid] = "neutral"
    return result


# === FASTAPI ===
app = FastAPI(title="Bank Feedback Analyzer")


@app.post("/analyze")
def analyze_feedback(full_text: str):
    if not full_text or not full_text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")

    try:
        # 1. Предсказание тем
        cleaned = preprocess_for_classifier(full_text)
        y_pred = topic_model.predict([cleaned])
        topic_ids = list(mlb.inverse_transform(y_pred)[0])

        # 2. Тональность по темам
        sentiment = analyze_sentiment_by_topic(full_text, topic_ids)

        return {
            "topics": topic_ids,
            "sentiment_by_topic": sentiment
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# Запуск: uvicorn api_service:app --reload