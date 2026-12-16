# genbook — определение жанра книги по описанию

Групповой проект по NLP: классификация аннотаций книг Goodreads по 5 жанрам
(History & Politics, Mystery & Thriller, Romance, Science Fiction & Fantasy, Self-Help & Wellness).

## Структура

| Путь | Что это |
|---|---|
| `colab/genbook.ipynb` | Главный ноутбук: данные → предобработка → BPE → TF-IDF+SVM → LDA → BiGRU → DistilBERT → LLM → сравнение → устойчивость |
| `colab/textprep.py` | Предобработка текста (создаётся ноутбуком, её же использует бот) |
| `colab/prepare_data.py`, `colab/baseline.py` | Ранние скрипты подготовки данных и базовой модели |
| `bot/bot.py` | Telegram-бот (бонус) на модели TF-IDF + SVM |

## Как запустить ноутбук

Google Colab: `Runtime → Change runtime type → T4 GPU`, затем `Runtime → Run all` (≈15–20 минут).
Локально: `pip install -r colab/requirements.txt` (torch с CUDA ставить с сайта pytorch.org), затем Run All.

## Как запустить бота

1. Выполнить ноутбук: он создаёт `colab/svm.joblib` и `colab/textprep.py`.
   Модель нужно обучать в той же версии scikit-learn, в которой запускается бот.
2. Получить токен у @BotFather и записать в `.env` в корне проекта: `TELEGRAM_TOKEN=...`
   (`.env` в `.gitignore`, в репозиторий не попадает).
3. `pip install -r bot/requirements.txt`
4. `python bot/bot.py`

Бот понимает только английские описания: на русский/казахский текст он предупреждает, что модель обучена на английском.
