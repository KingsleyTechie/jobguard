import json

import pytest

from jobguard.model import DEFAULT_LABELS, DEFAULT_MODEL_ID, Prediction, resolve_labels


def test_defaults():
    assert DEFAULT_LABELS == ("Fake", "Invalid", "Real")
    assert DEFAULT_MODEL_ID.endswith("/jobguard-distilbert")


@pytest.mark.parametrize("id2label", [None, {}, {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
                                      {"0": "LABEL_0", "1": "LABEL_1", "2": "LABEL_2"}])
def test_generic_labels_fall_back_to_encoder_order(id2label):
    assert resolve_labels(id2label) == DEFAULT_LABELS


def test_named_labels_are_used_in_index_order():
    assert resolve_labels({"2": "Real", "0": "Fake", "1": "Invalid"}) == ("Fake", "Invalid", "Real")


def test_labels_json_wins(tmp_path):
    (tmp_path / "labels.json").write_text(json.dumps(["A", "B", "C"]))
    assert resolve_labels({0: "Fake", 1: "Invalid", 2: "Real"}, tmp_path) == ("A", "B", "C")


def test_predict_returns_prediction(guard):
    p = guard.predict("Pay a processing fee to start")
    assert isinstance(p, Prediction)
    assert p.label == "Fake"
    assert p.confidence == pytest.approx(0.9)
    assert set(p.probabilities) == {"Fake", "Invalid", "Real"}
    assert p.red_flags == {"upfront_payment": ["processing fee"]}


def test_predict_batch_keeps_order(guard):
    labels = [p.label for p in guard.predict_batch(["Hiring now", "x " * 30 + "fee", "a normal long job advert text"])]
    assert labels == ["Invalid", "Fake", "Real"]


def test_to_dict_is_json_serialisable(guard):
    json.dumps(guard.predict("hello there general kenobi").to_dict())
