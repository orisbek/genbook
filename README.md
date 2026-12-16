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

## Как запустить бота локально

1. Модель `colab/svm.joblib` уже лежит в репозитории. Если переобучили её в ноутбуке, закоммитьте файл заново.
   Модель обучена в scikit-learn 1.7.2, бот должен запускаться в той же версии (закреплена в `bot/requirements.txt`).
2. Получить токен у @BotFather и записать в `.env` в корне проекта: `TELEGRAM_TOKEN=...`
   (`.env` в `.gitignore`, в репозиторий не попадает).
3. `pip install -r bot/requirements.txt`
4. `python bot/bot.py`: бот работает через long polling, пока открыт терминал.

## Как запустить бота на сервере

Бот собирается в Docker-образ (`Dockerfile` в корне). Режим выбирается переменными окружения:

| Переменная | Значение |
|---|---|
| `TELEGRAM_TOKEN` | токен от @BotFather (обязательно) |
| `WEBHOOK_URL` | публичный https-адрес сервиса. Если задан, бот работает через webhook, иначе через polling |
| `PORT` | порт для webhook (по умолчанию 8080, хостинги обычно задают его сами) |

**Render (бесплатно):** запушить репозиторий на GitHub → на render.com `New → Blueprint` → выбрать репозиторий
(подхватится `render.yaml`) → ввести `TELEGRAM_TOKEN`. `WEBHOOK_URL` задавать не нужно: бот берёт адрес из `RENDER_EXTERNAL_URL`.
Бесплатный сервис засыпает после 15 минут без запросов, поэтому первое сообщение после паузы обрабатывается 30–60 секунд.

**Любой VPS или хостинг с Docker** (always-on, через polling):

```bash
docker build -t genbook-bot .
docker run -d --restart unless-stopped -e TELEGRAM_TOKEN=... genbook-bot
```

Один токен нельзя одновременно использовать в двух местах: перед запуском на сервере остановите локального бота.
Если бот был на webhook, а потом запущен через polling, PTB сам снимает webhook при старте.

Бот понимает только английские описания: на русский/казахский текст он предупреждает, что модель обучена на английском.
