from datasets import load_dataset
import pandas as pd

ds = load_dataset("pszemraj/goodreads-bookgenres", "default")

# номер колонки в Genres -> название (из карточки датасета)
LABELS = {
    0: "History & Politics",
    2: "Mystery & Thriller",
    4: "Self-Help & Wellness",
    7: "Science Fiction & Fantasy",
    12: "Romance",
}


def prepare(split):
    df = split.to_pandas()

    def single_genre(flags):
        found = [name for i, name in LABELS.items() if flags[i] == 1]
        return found[0] if len(found) == 1 else None

    df["label"] = df["Genres"].apply(single_genre)
    df = df.dropna(subset=["label", "Description"])
    df = df[df["Description"].str.split().str.len() >= 15]
    df = df.rename(columns={"Book": "title", "Description": "text"})
    return df[["title", "text", "label"]]


test = prepare(ds["test"])
val = prepare(ds["validation"])
train = prepare(ds["train"])


def key(s):
    return s.str.lower().str.split().str.join(" ")


# убираем дубликаты и утечку между выборками
test = test[~key(test["text"]).duplicated()]
val = val[~key(val["text"]).duplicated() & ~key(val["text"]).isin(key(test["text"]))]
seen = pd.concat([key(test["text"]), key(val["text"])])
train = train[~key(train["text"]).duplicated() & ~key(train["text"]).isin(seen)]

for name, df in [("train", train), ("val", val), ("test", test)]:
    df.to_csv(f"{name}.csv", index=False)
    print(f"\n{name}: {len(df)}")
    print(df["label"].value_counts())

total = pd.concat([train, val, test])
print("\nВсего:", len(total))
print(total["label"].value_counts())
assert len(total) >= 2000, "Меньше 2000 документов: добавьте жанр в LABELS"
assert total["label"].value_counts().min() >= 200, "В каком-то жанре меньше 200 примеров"