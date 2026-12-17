"""Telegram-бот: определяет жанр книги по описанию на английском, русском или казахском (TF-IDF + LinearSVC).

Локальный запуск (long polling):
    1. Создать файл .env в корне проекта со строкой TELEGRAM_TOKEN=<токен от @BotFather>.
    2. pip install -r bot/requirements.txt
    3. python bot/bot.py

На сервере (webhook): задать TELEGRAM_TOKEN и WEBHOOK_URL (публичный https-адрес сервиса),
бот слушает порт из переменной PORT. На Render WEBHOOK_URL подставляется сам из RENDER_EXTERNAL_URL.
Модель colab/svm_multi.joblib (из colab/multilingual.py) лежит в репозитории; после переобучения её нужно закоммитить заново.
"""
import hashlib
import logging
import os
import sys
from pathlib import Path

import joblib
import numpy as np
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "colab"))
from textprep import clean, tokenize  # noqa: E402  та же предобработка, что при обучении

MIN_WORDS = 15  # как в датасете: более короткие описания мы не использовали
GENRES_RU = {
    "History & Politics": "📜 История и политика",
    "Mystery & Thriller": "🔍 Детектив и триллер",
    "Romance": "💕 Любовный роман",
    "Science Fiction & Fantasy": "🚀 Фантастика и фэнтези",
    "Self-Help & Wellness": "🌱 Саморазвитие и психология",
}

bundle = joblib.load(ROOT / "colab" / "svm_multi.joblib")
model, variant = bundle["model"], bundle["variant"]

HELP = (
    "Пришлите мне описание (аннотацию) книги на русском, казахском или английском, и я определю жанр.\n"
    "Кітаптың аннотациясын қазақ, орыс немесе ағылшын тілінде жіберіңіз, мен жанрын анықтаймын.\n\n"
    "Я различаю 5 жанров:\n" + "\n".join(GENRES_RU.values()) + "\n\n"
    f"Лучше присылать текст от {MIN_WORDS} слов: чем длиннее описание, тем точнее ответ.\n"
    "Модель: TF-IDF + линейный SVM, обучена на аннотациях Goodreads и их машинном переводе на русский и казахский."
)


KAZAKH_LETTERS = set("әіңғүұқөһ")
LANG_NAMES = {"en": "🇬🇧 английский", "ru": "🇷🇺 русский", "kk": "🇰🇿 казахский"}


def detect_lang(text):
    letters = [c for c in text.lower() if c.isalpha()]
    cyrillic = [c for c in letters if "а" <= c <= "я" or c == "ё" or c in KAZAKH_LETTERS]
    if len(cyrillic) < 0.3 * max(len(letters), 1):
        return "en"
    # специфические казахские буквы в русском тексте не встречаются
    return "kk" if sum(c in KAZAKH_LETTERS for c in cyrillic) >= max(2, 0.01 * len(cyrillic)) else "ru"


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def classify(text):
    scores = model.decision_function([clean(text, variant)])[0]
    # оценки SVM не являются вероятностями; softmax лишь переводит их в наглядную шкалу
    probs = softmax(scores * 3)
    order = np.argsort(probs)[::-1]
    return [(model.classes_[i], probs[i]) for i in order]


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Привет! " + HELP)


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    words = tokenize(text)
    if len(words) < 3:
        await update.message.reply_text("Слишком короткий текст. Пришлите описание книги хотя бы из пары предложений.")
        return

    ranking = classify(text)
    (best, p_best), (second, p_second) = ranking[0], ranking[1]
    lines = [f"Жанр: *{GENRES_RU[best]}*", f"Язык: {LANG_NAMES[detect_lang(text)]}", ""]
    for genre, p in ranking:
        bar = "█" * round(p * 10) + "░" * (10 - round(p * 10))
        lines.append(f"`{bar}` {GENRES_RU[genre]}")
    if p_best - p_second < 0.15:
        lines += ["", f"Не уверен: описание похоже и на «{GENRES_RU[second]}»."]
    if len(words) < MIN_WORDS:
        lines += ["", f"⚠️ Текст короче {MIN_WORDS} слов, ответ может быть неточным."]
    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")


def load_token():
    token = os.environ.get("TELEGRAM_TOKEN")
    env = ROOT / ".env"
    if not token and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("TELEGRAM_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"')
    if not token:
        sys.exit("Нет токена: задайте TELEGRAM_TOKEN в переменных окружения или в файле .env")
    return token


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # иначе в лог попадает токен из URL запросов
    app = Application.builder().token(load_token()).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    webhook_url = os.environ.get("WEBHOOK_URL") or os.environ.get("RENDER_EXTERNAL_URL")
    if webhook_url:
        token = app.bot.token
        # секрет в заголовке запроса: чужие POST-запросы на этот адрес бот отбросит
        secret = hashlib.sha256(token.encode()).hexdigest()[:32]
        app.run_webhook(
            listen="0.0.0.0",
            port=int(os.environ.get("PORT", 8080)),
            url_path="telegram",
            webhook_url=webhook_url.rstrip("/") + "/telegram",
            secret_token=secret,
        )
    else:
        app.run_polling()


if __name__ == "__main__":
    main()
