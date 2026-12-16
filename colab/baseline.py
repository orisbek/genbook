import random
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

from textprep import VARIANTS, clean, tokenize

random.seed(42)
np.random.seed(42)

train, val, test = (pd.read_csv(f"{n}.csv") for n in ("train", "val", "test"))

# 1. Карточка данных и статистика (только train)
for label, group in train.groupby("label"):
    print(f"\n[{label}] {group['text'].iloc[0][:300]}")
tokens = [tokenize(t) for t in train["text"]]
lengths = pd.Series([len(t) for t in tokens])
counts = Counter(w for t in tokens for w in t)
print("\nДлина текстов в словах:\n", lengths.describe())
print("Размер словаря:", len(counts))
print("Частые слова:", counts.most_common(20))
print("Без стоп-слов:", [(w, c) for w, c in counts.most_common(300) if w not in ENGLISH_STOP_WORDS][:20])

# 2. BPE против словарной токенизации
bpe = Tokenizer(models.BPE(unk_token="[UNK]"))
bpe.normalizer = normalizers.Lowercase()
bpe.pre_tokenizer = pre_tokenizers.Whitespace()
bpe.train_from_iterator(train["text"], trainers.BpeTrainer(vocab_size=8000, special_tokens=["[UNK]"]))
bpe.save("bpe.json")

word_vocab = {w for w, c in counts.items() if c >= 2}
val_words = [w for t in val["text"] for w in tokenize(t)]
val_bpe = [p for t in val["text"] for p in bpe.encode(t).tokens]
print(f"\nСловарь: слова {len(word_vocab)}, BPE {bpe.get_vocab_size()}")
print(f"Незнакомые на val: слова {np.mean([w not in word_vocab for w in val_words]):.2%}, "
      f"BPE {np.mean([p == '[UNK]' for p in val_bpe]):.2%}")
for word in sorted({w for w in val_words if w not in word_vocab}, key=lambda w: (-len(w), w))[:5]:
    print(word, "->", bpe.encode(word).tokens)

# 3. TF-IDF + SVM: вариант предобработки и C выбираются по val
results = []
for variant in VARIANTS:
    x_train = [clean(t, variant) for t in train["text"]]
    x_val = [clean(t, variant) for t in val["text"]]
    for C in (0.1, 0.3, 1, 3):
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LinearSVC(C=C, class_weight="balanced", random_state=42),
        )
        model.fit(x_train, train["label"])
        score = f1_score(val["label"], model.predict(x_val), average="macro")
        results.append((score, variant, C, model))

table = pd.DataFrame([r[:3] for r in results], columns=["val_macro_f1", "variant", "C"])
print("\n", table.sort_values("val_macro_f1", ascending=False).to_string(index=False))
score, variant, C, model = max(results, key=lambda r: r[0])

# 4. Самые важные признаки по классам
names = model[0].get_feature_names_out()
for label, weights in zip(model[1].classes_, model[1].coef_):
    print(f"\n{label}: {', '.join(names[np.argsort(weights)[::-1][:15]])}")

# 5. Финальная оценка на test (один раз)
pred = model.predict([clean(t, variant) for t in test["text"]])
print(f"\nЛучший вариант: {variant}, C={C}")
print(classification_report(test["label"], pred, digits=3))
test.assign(pred=pred).to_csv("pred_svm.csv", index=False)
joblib.dump({"model": model, "variant": variant}, "svm.joblib")