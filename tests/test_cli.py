import csv
import json

import pytest

from jobguard import cli


@pytest.fixture(autouse=True)
def no_model(monkeypatch, guard):
    monkeypatch.setattr(cli, "_load", lambda args: guard)


def test_predict_text(capsys):
    assert cli.main(["predict", "Pay", "the", "processing", "fee", "now"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Fake")
    assert "processing fee" in out


def test_predict_json(capsys):
    assert cli.main(["predict", "--json", "a perfectly ordinary job advert text"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "Real"


def test_predict_csv(tmp_path, capsys):
    src = tmp_path / "jobs.csv"
    with src.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "text"])
        w.writerows([[1, "Hiring now"], [2, "pay the fee on whatsapp please now"], [3, "normal nursing job in Lagos"]])
    assert cli.main(["predict", "--file", str(src)]) == 0
    rows = list(csv.DictReader((tmp_path / "jobs_predictions.csv").open(encoding="utf-8")))
    assert [r["label"] for r in rows] == ["Invalid", "Fake", "Real"]
    assert {"p_Fake", "p_Invalid", "p_Real", "confidence"} <= set(rows[0])


def test_predict_csv_missing_column(tmp_path):
    src = tmp_path / "jobs.csv"
    src.write_text("id,body\n1,hello\n", encoding="utf-8")
    assert cli.main(["predict", "--file", str(src)]) == 2


def test_info(capsys):
    assert cli.main(["info"]) == 0
    assert "Fake" in capsys.readouterr().out
