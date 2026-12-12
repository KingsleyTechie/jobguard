"""Class balancing: EDA augmentation, scam seeded augmentation and Invalid generators.

Mirrors section 6 of the notebook.
"""

from __future__ import annotations

import random

from jobguard.lexicon import ALL_SCAM_PHRASES

RANDOM_WORDS = ["job", "work", "apply", "now", "urgent", "click", "here", "info", "position", "role",
                "opening", "vacancy", "hire", "team", "company", "remote", "salary", "email", "contact",
                "details", "asap", "today", "resume", "cv", "send", "call", "needed", "wanted", "fast", "start"]
SYMBOL_POOL = "!@#$%^&*()_+-=[]{}|;:,.<>/?~`"
PLACEHOLDER_TOKENS = ["[COMPANY NAME]", "[JOB TITLE]", "TBD", "TODO", "N/A", "xxxxx", "{{role}}",
                      "<<insert here>>", "???", "REPLACE_ME"]
HTML_FRAGMENTS = ["<p>", "</p>", "<h3>", "</h3>", "<b>", "</b>", "<ul>", "</ul>", "<li>", "</li>",
                  "<br>", "&amp;", "&nbsp;"]


def _synonym(word: str, rng: random.Random) -> str:
    try:
        from nltk.corpus import wordnet
        lemmas = {lem.name().replace("_", " ") for syn in wordnet.synsets(word) for lem in syn.lemmas()}
    except (ImportError, LookupError):  # nltk or its WordNet data not installed
        return word
    lemmas.discard(word)
    lemmas = {w for w in lemmas if w.lower() != word.lower()}
    return rng.choice(sorted(lemmas)) if lemmas else word


def eda_synonym_replacement(text: str, rng: random.Random, n: int = 2) -> str:
    words = text.split()
    if len(words) < 4:
        return text
    for i in rng.sample(range(len(words)), min(n, len(words))):
        words[i] = _synonym(words[i], rng)
    return " ".join(words)


def eda_random_swap(text: str, rng: random.Random, n: int = 2) -> str:
    words = text.split()
    if len(words) < 4:
        return text
    for _ in range(n):
        i, j = rng.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    return " ".join(words)


def eda_random_deletion(text: str, rng: random.Random, p: float = 0.1) -> str:
    words = text.split()
    if len(words) < 4:
        return text
    kept = [w for w in words if rng.random() > p]
    return " ".join(kept) if kept else text


def eda_augment(text: str, rng: random.Random) -> str:
    op = rng.choice([eda_synonym_replacement, eda_random_swap, eda_random_deletion])
    return op(text, rng)


def scam_seeded_augment(text: str, rng: random.Random) -> str:
    """Insert one FTC/BBB scam phrase at a random position."""
    phrase = rng.choice(ALL_SCAM_PHRASES)
    words = text.split()
    if len(words) < 3:
        return f"{text} {phrase}."
    words.insert(rng.randint(0, len(words)), phrase + ",")
    return " ".join(words)


def generate_invalid_text(rng: random.Random) -> str:
    """One synthetic Invalid posting in one of seven styles."""
    style = rng.randrange(7)
    if style == 0:
        return " ".join("".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", k=rng.randint(5, 12)))
                        for _ in range(rng.randint(1, 4)))
    if style == 1:
        return "".join(rng.choices(SYMBOL_POOL + " ", k=rng.randint(10, 40)))
    if style == 2:
        return rng.choice(["Hiring now!!", "Apply asap", "Job available", "URGENT HIRE", "Vacancy. Contact us.",
                           "Quick job, DM for info."])
    if style == 3:
        return " ".join(rng.choices(HTML_FRAGMENTS, k=rng.randint(4, 8))) + " " + \
            " ".join(rng.choices(RANDOM_WORDS, k=rng.randint(3, 6)))
    if style == 4:
        return " ".join(rng.choices(PLACEHOLDER_TOKENS, k=rng.randint(3, 6)))
    if style == 5:
        email = f"{rng.choice(['hr', 'jobs', 'info', 'recruit'])}{rng.randint(1, 999)}@example.com"
        phone = f"+{rng.randint(1, 999)}-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
        return rng.choice([f"Send CV to {email}", f"Call {phone} now", f"WhatsApp only {phone}"])
    words = rng.choices(RANDOM_WORDS, k=rng.randint(5, 10))
    rng.shuffle(words)
    return " ".join(words).capitalize()


def balance(df, target_per_class: int, seed: int = 42):
    """Down-sample large classes and augment small ones to exactly ``target_per_class`` rows each."""
    import pandas as pd

    rng = random.Random(seed)
    parts = []
    for lbl in ("Real", "Fake", "Invalid"):
        subset = df[df["label"] == lbl]
        if len(subset) >= target_per_class:
            parts.append(subset.sample(n=target_per_class, random_state=seed)[["text", "label"]])
            continue
        parts.append(subset[["text", "label"]])
        need = target_per_class - len(subset)
        pool = subset["text"].tolist()
        if lbl == "Invalid" or not pool:
            new = [generate_invalid_text(rng) for _ in range(need)]
        elif lbl == "Fake":
            new = []
            for _ in range(need):
                aug = eda_augment(rng.choice(pool), rng)
                new.append(scam_seeded_augment(aug, rng) if rng.random() > 0.5 else aug)
        else:
            new = [eda_augment(rng.choice(pool), rng) for _ in range(need)]
        parts.append(pd.DataFrame({"text": new, "label": lbl}))
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
