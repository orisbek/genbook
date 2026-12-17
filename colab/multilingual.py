"""Трёхъязычный классификатор (английский, русский, казахский) для Telegram-бота.

Русские и казахские данные получены машинным переводом (translate_data.py). Обучаем TF-IDF + LinearSVC
сразу на трёх языках. Символьные n-граммы учитывают богатую морфологию русского и казахского:
у слов «кітап», «кітаптың», «кітаптар» общие n-граммы, а словарные признаки считают их разными словами.
Параметры выбираются по средней macro-F1 на val трёх языков, test смотрим один раз.
Результат: svm_multi.joblib (его загружает бот).
"""
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from textprep import clean

random.seed(42)
np.random.seed(42)
LANGS = ["en", "ru", "kk"]


def load(split):
    frames = {}
    for lang in LANGS:
        df = pd.read_csv(f"{split}.csv" if lang == "en" else f"{split}_{lang}.csv")
        frames[lang] = df.assign(text=[clean(t, "basic") for t in df["text"]], lang=lang)
    return frames


train, val, test = load("train"), load("val"), load("test")
train_all = pd.concat(train.values(), ignore_index=True)


def features(kind):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                           max_features=300_000)
    return {"word": word, "char": char, "word+char": make_union(word, char)}[kind]


def scores(model, frames):
    return {lang: f1_score(df["label"], model.predict(df["text"]), average="macro") for lang, df in frames.items()}


# 0. Английская модель из baseline на переведённых текстах: без перевода данных она не переносится
en_only = make_pipeline(features("word"), LinearSVC(C=0.3, class_weight="balanced", random_state=42))
en_only.fit(train["en"]["text"], train["en"]["label"])
print("Только английский train, val macro-F1:", {k: round(v, 3) for k, v in scores(en_only, val).items()})

# 1. Выбор признаков и C по средней val macro-F1 трёх языков
rows, best = [], None
for kind in ["word", "char", "word+char"]:
    for C in (0.1, 0.3, 1):
        model = make_pipeline(features(kind), LinearSVC(C=C, class_weight="balanced", random_state=42))
        model.fit(train_all["text"], train_all["label"])
        s = scores(model, val)
        mean = np.mean(list(s.values()))
        rows.append({"features": kind, "C": C, **{k: round(v, 3) for k, v in s.items()}, "mean": round(mean, 3)})
        print(rows[-1])
        if best is None or mean > best[0]:
            best = (mean, kind, C, model)

print("\n", pd.DataFrame(rows).sort_values("mean", ascending=False).to_string(index=False))
_, kind, C, model = best

# 2. Финальная оценка на test (один раз)
print(f"\nЛучший вариант: {kind}, C={C}")
for lang, df in test.items():
    pred = model.predict(df["text"])
    print(f"\n=== test [{lang}] macro-F1 = {f1_score(df['label'], pred, average='macro'):.3f}")
    print(classification_report(df["label"], pred, digits=3))

joblib.dump({"model": model, "variant": "basic", "langs": LANGS}, "svm_multi.joblib", compress=3)
