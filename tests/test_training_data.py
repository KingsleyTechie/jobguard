import random

import pandas as pd

import augment
import data
import prepare_data


def _write_raw(folder):
    emscad = pd.DataFrame({
        "title": [f"Engineer {i}" for i in range(40)],
        "description": [f"Design and build bridges for project number {i} with our team" for i in range(40)],
        "fraudulent": ["t" if i < 6 else "f" for i in range(40)],
    })
    difraud = pd.DataFrame({
        "title": [f"Analyst {i}" for i in range(30)],
        "description": [f"Analyse sales data for region {i} and report weekly" for i in range(30)],
        "fraudulent": [1 if i < 4 else 0 for i in range(30)],
    })
    invalid = pd.DataFrame({"description": [f"zzqx {i} qwerty asdf ghjk lmnop" for i in range(10)],
                            "label": ["Invalid"] * 10})
    emscad.to_csv(folder / "EMSCAD.csv", index=False, encoding="latin1")
    difraud.to_csv(folder / "Difraud.csv", index=False)
    invalid.to_csv(folder / "invalid_synthetic.csv", index=False)


def test_classify_dataset():
    assert data.classify_dataset(pd.DataFrame({"fraudulent": ["f", "t"]}), "a.csv") == "emscad_style"
    assert data.classify_dataset(pd.DataFrame({"fraudulent": [0, 1]}), "b.csv") == "difraud_style"
    assert data.classify_dataset(pd.DataFrame({"label": ["Invalid"]}), "c.csv") == "invalid_prelabeled"


def test_unify(tmp_path):
    _write_raw(tmp_path)
    df = data.load_directory(str(tmp_path))
    assert set(df.columns) == {"text", "label", "source"}
    assert df["label"].value_counts().to_dict() == {"Real": 60, "Fake": 10, "Invalid": 10}
    assert set(df["source"]) == {"EMSCAD", "DIFRAUD", "invalid_synthetic.csv"}


def test_eda_operations_keep_short_text():
    rng = random.Random(0)
    assert augment.eda_random_swap("too short", rng) == "too short"
    assert augment.eda_random_deletion("one two three", rng) == "one two three"


def test_scam_seeded_augment_inserts_phrase():
    rng = random.Random(1)
    out = augment.scam_seeded_augment("we are hiring a new driver for our office", rng)
    assert any(p in out for p in augment.ALL_SCAM_PHRASES)


def test_invalid_generator_is_varied():
    rng = random.Random(2)
    samples = {augment.generate_invalid_text(rng) for _ in range(200)}
    assert len(samples) > 50
    assert all(isinstance(s, str) and s for s in samples)


def test_balance_hits_target_exactly():
    df = pd.DataFrame({"text": ["real job text here please"] * 50 + ["fake job pay fee now"] * 5 + ["zz"] * 2,
                       "label": ["Real"] * 50 + ["Fake"] * 5 + ["Invalid"] * 2})
    out = augment.balance(df, 20, seed=0)
    assert out["label"].value_counts().to_dict() == {"Real": 20, "Fake": 20, "Invalid": 20}


def test_prepare_data_split_first(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    _write_raw(raw)
    assert prepare_data.main(["--data-dir", str(raw), "--out", str(out), "--target-per-class", "40"]) == 0
    train, val, test = (pd.read_csv(out / f"{s}.csv") for s in ("train", "val", "test"))
    assert set(train["label"]) == {"Real", "Fake", "Invalid"}
    original = set(data.load_directory(str(raw))["text"])
    # with the default protocol, validation and test hold only original postings
    assert set(val["text"]) <= original
    assert set(test["text"]) <= original
    assert not set(test["text"]) & set(train["text"])
    assert (train["label_id"] == train["label"].map(["Fake", "Invalid", "Real"].index)).all()


def test_prepare_data_notebook_protocol(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    _write_raw(raw)
    assert prepare_data.main(["--data-dir", str(raw), "--out", str(out), "--target-per-class", "40",
                              "--augment-before-split"]) == 0
    sizes = [len(pd.read_csv(out / f"{s}.csv")) for s in ("train", "val", "test")]
    assert sum(sizes) == 120
