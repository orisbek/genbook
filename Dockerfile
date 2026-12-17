FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1
WORKDIR /app

COPY bot/requirements.txt bot/requirements.txt
RUN pip install --no-cache-dir -r bot/requirements.txt

COPY bot/bot.py bot/bot.py
COPY colab/textprep.py colab/svm_multi.joblib colab/

CMD ["python", "bot/bot.py"]
