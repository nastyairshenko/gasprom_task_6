import json
import pickle
import spacy
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from collections import defaultdict
import pandas as pd
from tqdm import tqdm
import re

# ==========================
# 1. Инициализация моделей
# ==========================
print("🔄 Загрузка spaCy...")
nlp = spacy.load("ru_core_news_sm", disable=["parser", "ner"])
if "sentencizer" not in nlp.pipe_names:
    nlp.add_pipe("sentencizer")

print("🔄 Загрузка модели для анализа тональности...")
model_name = "blanchefort/rubert-base-cased-sentiment"  # Дообученная модель
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
print(f"✅ Устройство: {device}")

# Метки модели
LABEL_MAP = {
    0: "положительный",
    1: "нейтральный",
    2: "отрицательный"
}

# Загрузка тем из pickle
print("🔄 Загрузка тем из themes.pkl...")
try:
    with open("themes.pkl", "rb") as f:
        THEMES = pickle.load(f)
except FileNotFoundError:
    print("❌ Файл themes.pkl не найден!")
    exit(1)

if not isinstance(THEMES, dict):
    raise ValueError("Файл themes.pkl должен содержать словарь: {номер_услуги: [фразы]}")

# Создание обратного словаря фраз
PHRASE_TO_ASPECT = {}
for aspect, phrases in THEMES.items():
    if isinstance(phrases, (list, tuple)):
        for phrase in phrases:
            if isinstance(phrase, str):
                # Лемматизируем фразу
                doc = nlp(phrase.lower())
                lemmatized_phrase = " ".join(
                    token.lemma_.lower() for token in doc if not token.is_space and not token.is_punct)
                PHRASE_TO_ASPECT[lemmatized_phrase] = str(aspect)  # Аспект как строка
print(f"✅ Загружено {len(PHRASE_TO_ASPECT)} лемматизированных фраз")


# ==========================
# 2. Вспомогательные функции
# ==========================
def lemmatize_text(text, keep_stopwords=True, keep_punctuation=True):
    """Лемматизация текста с опциональным сохранением стоп-слов и пунктуации."""
    if not isinstance(text, str) or not text.strip():
        print("⚠️ Пустой текст")
        return []
    doc = nlp(text)
    if keep_stopwords and keep_punctuation:
        return [(token.lemma_.lower(), token.text) for token in doc if not token.is_space]
    elif keep_stopwords:
        return [(token.lemma_.lower(), token.text) for token in doc if not token.is_space and not token.is_punct]
    else:
        return [(token.lemma_.lower(), token.text) for token in doc if
                not token.is_space and not token.is_punct and not token.is_stop]


def get_sentence_sentiment(text):
    """Определение тональности текста."""
    if not text.strip():
        print("⚠️ Пустой текст для анализа тональности")
        return "нейтральный"
    try:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).cpu()
            pred_idx = torch.argmax(probs, dim=1).item()
        return LABEL_MAP.get(pred_idx, "нейтральный")
    except Exception as e:
        print(f"⚠️ Ошибка в модели: {e}")
        return "нейтральный"


def find_phrase_in_text(search_lemmas, full_tokens, phrase_lemmas, max_gap=3):
    """Поиск фразы в лемматизированном тексте с учетом разрывов и возврат позиций в полном тексте."""
    phrase_len = len(phrase_lemmas)
    matches = []
    # Сопоставляем индексы search_lemmas с full_tokens
    search_to_full = []
    full_idx = 0
    for lemma in search_lemmas:
        while full_idx < len(full_tokens) and full_tokens[full_idx][0] != lemma:
            full_idx += 1
        if full_idx < len(full_tokens):
            search_to_full.append(full_idx)
            full_idx += 1
        else:
            search_to_full.append(None)  # Нет соответствия
    for i in range(len(search_lemmas) - phrase_len + 1):
        match = True
        current_pos = i
        for j, phrase_word in enumerate(phrase_lemmas):
            found = False
            for k in range(current_pos, min(current_pos + max_gap + 1, len(search_lemmas))):
                if search_lemmas[k] == phrase_word:
                    found = True
                    current_pos = k + 1
                    break
            if not found:
                match = False
                break
        if match:
            # Переводим индекс в search_lemmas в индекс full_tokens
            raw_start = search_to_full[i] if i < len(search_to_full) and search_to_full[i] is not None else i
            matches.append(raw_start)
    return matches


# ==========================
# 3. Основная функция анализа
# ==========================
def analyze_text_sentiment(full_text, trigger_phrases_str, search_text, window_size=5):
    """
    Анализирует текст, находит сработавшие фразы в search_text и определяет их тональность в full_text.
    Возвращает словарь с аспектами и их тональностью, а также слова, влияющие на тональность.
    """
    if not isinstance(full_text, str) or not full_text.strip():
        print("⚠️ Пустой входной текст (full_text)")
        return {}, {}
    if not isinstance(search_text, str) or not search_text.strip():
        print("⚠️ Пустой текст для поиска (search_text)")
        return {}, {}
    if not isinstance(trigger_phrases_str, str) or not trigger_phrases_str.strip():
        print("⚠️ Пустые сработавшие фразы")
        return {}, {}

    # Разделяем сработавшие фразы и лемматизируем их
    trigger_phrases = []
    for p in trigger_phrases_str.split(","):
        p = p.strip().lower()
        if p:
            doc = nlp(p)
            lemmatized_p = " ".join(token.lemma_.lower() for token in doc if not token.is_space and not token.is_punct)
            trigger_phrases.append(lemmatized_p)

    if not trigger_phrases:
        print("⚠️ Нет валидных сработавших фраз")
        return {}, {}

    # Лемматизация полного текста для анализа тональности (сохраняем стоп-слова и пунктуацию)
    full_text_pairs = lemmatize_text(full_text, keep_stopwords=True, keep_punctuation=True)
    full_tokens = full_text_pairs  # Сохраняем пары (лемма, токен)

    # Лемматизация текста для поиска фраз (без стоп-слов и пунктуации)
    search_lemma_pairs = lemmatize_text(search_text, keep_stopwords=False, keep_punctuation=False)
    search_lemmas = [lemma for lemma, _ in search_lemma_pairs]

    if not search_lemmas:
        print("⚠️ Текст для поиска не содержит токенов после лемматизации")
        return {}, {}

    final_sentiment = {}
    final_evidence = defaultdict(set)

    for phrase in trigger_phrases:
        phrase_lemmas = phrase.split()
        if not phrase_lemmas:
            continue

        # Поиск фразы в search_lemmas с учетом разрывов
        matches = find_phrase_in_text(search_lemmas, full_tokens, phrase_lemmas, max_gap=3)

        for start_idx in matches:
            # Используем индекс в full_tokens для извлечения окна
            approx_start = max(0, start_idx - window_size)
            approx_end = min(len(full_tokens), start_idx + len(phrase_lemmas) + window_size)
            window_text = " ".join(token for _, token in full_tokens[approx_start:approx_end])

            # Определяем тональность окна
            sent_label = get_sentence_sentiment(window_text)

            # Определяем аспект
            aspect = PHRASE_TO_ASPECT.get(phrase)
            if aspect and aspect not in final_sentiment:
                final_sentiment[aspect] = sent_label
                final_evidence[aspect].add(window_text)
                print(
                    f"📌 Найдена фраза '{phrase}' для аспекта '{aspect}', тональность: {sent_label}, окно: {window_text}")

    evidence_dict = {k: list(v)[:3] for k, v in final_evidence.items()}
    return final_sentiment, evidence_dict


# ==========================
# 4. Применение к DataFrame и сохранение
# ==========================
def apply_sentiment_analysis(df, text_column="full_text_combined",
                             search_column="cleaned_lemmatized_text", phrases_col="words_services"):
    """Применяет анализ тональности к DataFrame и сохраняет результаты."""
    tqdm.pandas(desc="Анализ текстов")

    def process_row(row):
        sent, evid = analyze_text_sentiment(row[text_column], row.get(phrases_col, ""), row[search_column])
        return pd.Series([
            json.dumps(sent, ensure_ascii=False),
            json.dumps(evid, ensure_ascii=False)
        ])

    # Применяем анализ ко всему DataFrame
    df[["aspect_sentiment", "sentiment_evidence"]] = df.progress_apply(process_row, axis=1)

    # Сохраняем результаты в CSV
    output_path = "df_with_services.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"✅ Результаты сохранены в {output_path}")

    return df


# ==========================
# 5. Пример использования
# ==========================
if __name__ == "__main__":
    print("🔄 Загрузка данных...")
    try:
        df = pd.read_csv("resulting4.csv")
    except FileNotFoundError:
        print("❌ Файл df_with_services.csv не найден!")
        exit(1)

    # Проверка содержимого DataFrame
    print(f"📊 Размер DataFrame: {df.shape}")
    required_columns = ["full_text", "title", "cleaned_lemmatized_text", "words_services"]
    if all(col in df.columns for col in required_columns):
        # Создаем full_text_combined
        df["full_text_combined"] = df["title"].fillna("") + " " + df["full_text"].fillna("")
        print(f"📈 Первые 5 строк 'full_text_combined':\n{df['full_text_combined'].head().to_string()}")
        print(
            f"📈 Первые 5 строк 'cleaned_lemmatized_text':\n{df['cleaned_lemmatized_text'].head().to_string()}")
        print(f"📈 Первые 5 строк 'words_services':\n{df['words_services'].head().to_string()}")
    else:
        print(f"❌ В DataFrame отсутствуют необходимые колонки: {required_columns}")
        exit(1)

    df = apply_sentiment_analysis(df)
    print("\n📊 Результаты анализа (первые 5 строк):")
    print(df[["full_text_combined", "cleaned_lemmatized_text", "words_services", "aspect_sentiment",
              "sentiment_evidence"]].head().to_string())