"""Машинный перевод корпуса на русский и казахский (NLLB-200), чтобы модель понимала три языка.

Вход: train.csv, val.csv, test.csv (из prepare_data.py). Выход: {split}_ru.csv, {split}_kk.csv
с теми же строками и метками, колонка text переведена. Перевод идёт по предложениям: длинные
тексты NLLB переводит хуже и обрезает. Нужна GPU (≈30–40 минут на RTX 2060 для обоих языков).

    python translate_data.py            # все сплиты, оба языка
    python translate_data.py --limit 20 # быстрая проверка на 20 текстах
"""
import argparse
import os
import re
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # на некоторых сетях Xet-загрузка зависает

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL = "facebook/nllb-200-distilled-600M"
LANGS = {"ru": "rus_Cyrl", "kk": "kaz_Cyrl"}
BATCH = 48

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
args = parser.parse_args()

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL, src_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
model.to(device).eval()


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", str(text).strip())
    out = []
    for p in parts:  # очень длинные «предложения» (списки, без точек) режем по словам
        words = p.split()
        out += [" ".join(words[i:i + 80]) for i in range(0, len(words), 80)]
    return out


@torch.inference_mode()
def translate(sentences, lang):
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))  # похожие длины в одном батче
    result = [None] * len(sentences)
    for start in range(0, len(order), BATCH):
        idx = order[start:start + BATCH]
        enc = tok([sentences[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=200).to(device)
        gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(LANGS[lang]),
                             max_new_tokens=256, num_beams=1, do_sample=False)
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            result[i] = t
    return result


for split in args.splits:
    df = pd.read_csv(f"{split}.csv")
    if args.limit:
        df = df.head(args.limit)
    sents = [split_sentences(t) for t in df["text"]]
    flat = [s for doc in sents for s in doc]
    for lang in LANGS:
        out_path = f"{split}_{lang}{'_sample' if args.limit else ''}.csv"
        if os.path.exists(out_path) and not args.limit:
            print(f"{out_path} уже есть, пропускаю")
            continue
        t0 = time.time()
        tr = iter(translate(flat, lang))
        texts = [" ".join(next(tr) for _ in doc) for doc in sents]
        df.assign(text=texts).to_csv(out_path, index=False)
        print(f"{out_path}: {len(df)} текстов, {len(flat)} предложений, {time.time() - t0:.0f} с")
        print("  пример:", texts[0][:200])
