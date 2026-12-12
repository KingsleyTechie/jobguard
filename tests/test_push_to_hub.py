import json

import pytest

import push_to_hub


def test_prepare_folder_fixes_labels(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"0")
    (tmp_path / "config.json").write_text(json.dumps({"id2label": {"0": "LABEL_0", "1": "LABEL_1", "2": "LABEL_2"}}))
    labels = push_to_hub.prepare_folder(tmp_path)
    assert labels == ["Fake", "Invalid", "Real"]
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["id2label"] == {"0": "Fake", "1": "Invalid", "2": "Real"}
    assert cfg["label2id"] == {"Fake": 0, "Invalid": 1, "Real": 2}
    assert json.loads((tmp_path / "labels.json").read_text()) == labels
    assert (tmp_path / "README.md").read_text().startswith("---")


def test_prepare_folder_requires_weights(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        push_to_hub.prepare_folder(tmp_path)


def test_dry_run(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"0")
    (tmp_path / "config.json").write_text("{}")
    assert push_to_hub.main(["--folder", str(tmp_path), "--dry-run"]) == 0
