"""Алдын ала өңдеу. Осы модульді Telegram-бот та импорттайды."""
import re
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = SnowballStemmer("english")
VARIANTS = ["basic", "no_stop", "no_stop_stem"]


def tokenize(text):
    text = re.sub(r"https?://\S+|\S+@\S+", " ", str(text).lower())  # сілтемелер мен email-ді алып тастаймыз
    return re.findall(r"[^\W\d_]+", text)  # тек әріптер


def clean(text, variant):
    tokens = tokenize(text)
    if variant != "basic":
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    if variant == "no_stop_stem":
        tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)
