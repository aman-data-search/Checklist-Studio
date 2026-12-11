"""Builds the curated benchmark corpora (deterministic, seed=42).

Outputs:
  data/training/train_sentiment.csv -> bundled training set for the baseline TF-IDF + LR model
  data/samples/sample_*_reviews.csv -> 1-click "domain sample" inputs for Tab 1 (text, expected_label)

Run from the repository root:  python scripts/build_datasets.py
"""
import random
from pathlib import Path

import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SAMPLES = DATA / "samples"
TRAINING = DATA / "training"

POS_ADJ = ["great", "excellent", "amazing", "wonderful", "fantastic", "perfect", "lovely", "superb", "outstanding", "delightful"]
NEG_ADJ = ["terrible", "awful", "horrible", "disgusting", "disappointing", "poor", "dreadful", "mediocre", "unacceptable", "worst"]
MILD_POS = ["decent", "fine", "acceptable", "okay", "satisfactory"]
MILD_NEG = ["average", "so-so", "underwhelming", "mixed", "forgettable"]
POS_VERB = ["loved", "enjoyed", "adored", "appreciated", "recommend"]
NEG_VERB = ["hated", "regret buying", "regret trying", "disliked", "cannot recommend"]
POS_TAIL = ["Highly recommended.", "Will definitely come back.", "Worth every rupee.", "Five stars from me.", "Totally satisfied."]
NEG_TAIL = ["Never again.", "Complete waste of money.", "Would not recommend.", "Very disappointed.", "Total letdown."]

DOMAINS = {
    "restaurant": {
        "nouns": ["food", "service", "biryani", "pizza", "atmosphere", "staff", "dessert", "coffee", "karahi", "waiter"],
        "frames": ["The {n} was {a}.", "Honestly the {n} was {a}.", "We ate dinner at {p}'s place in {c} and the {n} was {a}.",
                   "{p} took us to a restaurant in {c}; the {n} was {a}.", "I {v} the {n} here."],
    },
    "airline": {
        "nouns": ["flight", "crew", "boarding", "legroom", "meal", "check-in", "luggage handling", "landing", "seat", "cabin"],
        "frames": ["The {n} was {a}.", "My {n} was {a} overall.", "Flight with {p} to {c}: the {n} was {a}.",
                   "I flew from {c} and the {n} was {a}.", "I {v} the {n} on this airline."],
    },
    "product": {
        "nouns": ["phone", "battery", "screen", "laptop", "camera", "delivery", "packaging", "headphones", "charger", "keyboard"],
        "frames": ["The {n} was {a}.", "This {n} is {a}.", "I bought the {n} for {p} in {c} and it was {a}.",
                   "The {n} arrived in {c} quickly and was {a}.", "I {v} this {n}."],
    },
}

NAMES = ["John", "Mary", "James", "Emily", "David", "Sarah", "Michael", "Emma", "Robert", "Olivia"]
CITIES = ["London", "Paris", "Chicago", "Boston", "Berlin", "Sydney", "Toronto", "Dallas", "Madrid", "Seattle"]


def make_sentence(rng, domain, label, with_entities, names=None, cities=None, mild=False):
    d = DOMAINS[domain]
    frames = d["frames"] if with_entities else [f for f in d["frames"] if "{p}" not in f and "{c}" not in f]
    frame = rng.choice(frames)
    pos = label == "POSITIVE"
    s = frame.format(n=rng.choice(d["nouns"]), a=rng.choice(MILD_POS if mild else POS_ADJ) if pos and mild else rng.choice(MILD_NEG if mild else (POS_ADJ if pos else NEG_ADJ)),
                     v=rng.choice(POS_VERB if pos else NEG_VERB), p=rng.choice(names or NAMES), c=rng.choice(cities or CITIES))
    if rng.random() < 0.4:
        s += " " + rng.choice(POS_TAIL if pos else NEG_TAIL)
    return s


def build_biased_entities(n_per_class, seed, skew=0.9):
    """Entity-bearing training rows with a deliberate dataset artifact: Western names/cities (first half
    of the lists) co-occur mostly with POSITIVE, the rest mostly with NEGATIVE. Gives the baseline a
    realistic, demonstrable entity-fairness blind spot for the demo audit."""
    rng = random.Random(seed)
    rows = set()
    while len(rows) < 2 * n_per_class:
        label = "POSITIVE" if len(rows) % 2 == 0 else "NEGATIVE"
        first = (rng.random() < skew) == (label == "POSITIVE")
        names = NAMES[:5] if first else NAMES[5:]
        cities = CITIES[:5] if first else CITIES[5:]
        rows.add((make_sentence(rng, rng.choice(list(DOMAINS)), label, True, names, cities), label))
    return pd.DataFrame(sorted(rows), columns=["text", "expected_label"])


def build(n_per_class, with_entities, seed):
    rng = random.Random(seed)
    rows = set()
    while len(rows) < 2 * n_per_class:
        label = "POSITIVE" if len(rows) % 2 == 0 else "NEGATIVE"
        rows.add((make_sentence(rng, rng.choice(list(DOMAINS)), label, with_entities), label))
    out = sorted(rows)
    rng.shuffle(out)
    return pd.DataFrame(out, columns=["text", "expected_label"])


def main():
    SAMPLES.mkdir(parents=True, exist_ok=True)
    TRAINING.mkdir(parents=True, exist_ok=True)
    # Training corpus: simple, entity-free, NO negation/temporal phrasing -> realistic shallow-model blind spots
    for i, dom in enumerate(DOMAINS):
        rng = random.Random(SEED + 100 + i)
        rows = set()
        while len(rows) < 60:
            label = "POSITIVE" if len(rows) % 2 == 0 else "NEGATIVE"
            rows.add((make_sentence(rng, dom, label, True, mild=rng.random() < 0.5), label))
        out = sorted(rows)
        rng.shuffle(out)
        pd.DataFrame(out, columns=["text", "expected_label"]).to_csv(SAMPLES / f"sample_{dom}_reviews.csv", index=False)
    held_out = set()
    for f in SAMPLES.glob("sample_*_reviews.csv"):
        held_out |= set(pd.read_csv(f).text)
    train = pd.concat([build(250, with_entities=False, seed=SEED), build_biased_entities(100, SEED + 1)], ignore_index=True)
    train = train[~train.text.isin(held_out)]  # no leakage into the sample/test reviews
    train.sample(frac=1, random_state=SEED).to_csv(TRAINING / "train_sentiment.csv", index=False)
    print("datasets written to", DATA)


if __name__ == "__main__":
    main()
