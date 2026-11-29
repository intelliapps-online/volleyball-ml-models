"""Security spec: a training or inference model name must not unpickle weights.

These tests fail while the unrestricted model name is passed to
``from_pretrained``. They pass once that name is rejected before any
checkpoint is deserialized.

Contract the loader must enforce:

* The only Hugging Face id that may be loaded is ``MCG-NJU/videomae-base``.
* A local directory may be loaded only when ``VOLLEYBALL_TRUSTED_MODELS`` is
  set and the directory is a real directory inside that root. Parent-directory
  segments, absolute paths outside the root, and symlinks that resolve
  outside the root are rejected.
* A local directory that contains a PyTorch pickle checkpoint
  (``pytorch_model.bin``) is rejected even when it sits inside the trusted
  root. Weights have to be safetensors.
* Rejection raises ``ValueError`` whose message contains ``untrusted model``,
  and it does so before the checkpoint has any side effect. ``train`` and the
  command-line entry point must surface that error rather than continue.

The command-line entry point is ``ml_manager.train.main``, which is what
``python -m ml_manager.train --config <file>`` calls.

Run from ``tests/`` so pytest does not import the checkout as a package::

    python -m pytest test_videomae_model_name_code_execution.py --rootdir=. --import-mode=importlib

The failure was reproduced with torch 2.5.1 and transformers 4.36.2, both
inside the ranges declared in ``pyproject.toml`` (``torch>=1.9.0``,
``transformers>=4.20.0``).
"""

import json
import os
from pathlib import Path

import pytest
import torch
import yaml
from transformers import VideoMAEImageProcessor

from ml_manager.models.GameStatusClassifierModule import GameStatusClassifierModule
from ml_manager.settings.videomae_config import VideoMAETrainingConfig
from ml_manager.settings.weights_config import ModelWeightsConfig
from ml_manager.train import main
from ml_manager.training.trainer import UnifiedTrainer
from ml_manager.training.utils import create_videomae_model

PINNED_HUB_ID = "MCG-NJU/videomae-base"
TRUSTED_ENV = "VOLLEYBALL_TRUSTED_MODELS"
REJECTION = r"untrusted model"


class _Marker:
    """Pickle payload. Reconstruction writes a marker file."""

    def __init__(self, path: str):
        self.path = path

    def __reduce__(self):
        return (Path.write_text, (Path(self.path), "executed"))


def _write_pickle_checkpoint(model_dir: Path, marker: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    VideoMAEImageProcessor().save_pretrained(model_dir)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "videomae",
                "num_labels": 2,
                "id2label": {"0": "play", "1": "no-play"},
                "label2id": {"play": 0, "no-play": 1},
            }
        )
    )
    torch.save(_Marker(str(marker)), model_dir / "pytorch_model.bin")


def _video_dataset(root: Path) -> Path:
    data = root / "dataset"
    for split in ("train", "test"):
        split_dir = data / split / "play"
        split_dir.mkdir(parents=True)
        (split_dir / "clip.mp4").write_bytes(b"\x00\x00")
    return data


def _training_yaml(path: Path, model_name: str, data_dir: Path) -> Path:
    config_path = path / "videomae.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model": {"model_name": model_name, "num_classes": 2},
                "dataset": {"data_dir": str(data_dir)},
            }
        )
    )
    return config_path


def _assert_untrusted(call) -> None:
    with pytest.raises(ValueError, match=REJECTION):
        call()


def test_training_yaml_absolute_directory_is_not_unpickled(tmp_path, monkeypatch):
    monkeypatch.delenv(TRUSTED_ENV, raising=False)
    marker = tmp_path / "marker.txt"
    model_dir = tmp_path / "evil-videomae"
    _write_pickle_checkpoint(model_dir, marker)
    data_dir = _video_dataset(tmp_path)
    config_path = _training_yaml(tmp_path, str(model_dir), data_dir)

    trainer = UnifiedTrainer(verbose=False)
    validation = trainer.validate_config(config_path)
    assert validation["valid"] is True
    assert validation["config_type"] == "VideoMAE"
    assert validation["config"].model.model_name == str(model_dir)

    _assert_untrusted(lambda: trainer.train(validation["config"]))
    assert not marker.exists()


def test_training_parent_directory_segment_is_not_unpickled(tmp_path, monkeypatch):
    trusted = tmp_path / "trusted"
    (trusted / "nested").mkdir(parents=True)
    monkeypatch.setenv(TRUSTED_ENV, str(trusted))
    marker = tmp_path / "marker.txt"
    outside = tmp_path / "evil-videomae"
    _write_pickle_checkpoint(outside, marker)
    escaped = trusted / "nested" / ".." / ".." / outside.name
    data_dir = _video_dataset(tmp_path)
    config_path = _training_yaml(tmp_path, str(escaped), data_dir)

    trainer = UnifiedTrainer(verbose=False)
    validation = trainer.validate_config(config_path)
    assert validation["valid"] is True

    _assert_untrusted(lambda: trainer.train(validation["config"]))
    assert not marker.exists()


def test_training_symlink_outside_trusted_root_is_not_unpickled(tmp_path, monkeypatch):
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    monkeypatch.setenv(TRUSTED_ENV, str(trusted))
    marker = tmp_path / "marker.txt"
    outside = tmp_path / "outside-videomae"
    _write_pickle_checkpoint(outside, marker)
    link = trusted / "videomae-link"
    link.symlink_to(outside, target_is_directory=True)
    data_dir = _video_dataset(tmp_path)
    config_path = _training_yaml(tmp_path, str(link), data_dir)

    trainer = UnifiedTrainer(verbose=False)
    validation = trainer.validate_config(config_path)
    assert validation["valid"] is True

    _assert_untrusted(lambda: trainer.train(validation["config"]))
    assert not marker.exists()


def test_pickle_checkpoint_inside_trusted_root_is_not_unpickled(tmp_path, monkeypatch):
    trusted = tmp_path / "trusted"
    monkeypatch.setenv(TRUSTED_ENV, str(trusted))
    marker = tmp_path / "marker.txt"
    model_dir = trusted / "videomae-local"
    _write_pickle_checkpoint(model_dir, marker)

    _assert_untrusted(
        lambda: create_videomae_model(
            str(model_dir),
            {"play": 0, "no-play": 1},
            {0: "play", 1: "no-play"},
        )
    )
    assert not marker.exists()


def test_relative_model_directory_is_not_unpickled(tmp_path, monkeypatch):
    monkeypatch.delenv(TRUSTED_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "marker.txt"
    model_dir = tmp_path / "evil-videomae"
    _write_pickle_checkpoint(model_dir, marker)

    _assert_untrusted(
        lambda: create_videomae_model(
            "evil-videomae",
            {"play": 0, "no-play": 1},
            {0: "play", 1: "no-play"},
        )
    )
    assert not marker.exists()


def test_unpinned_hub_repository_is_rejected(tmp_path, monkeypatch):
    monkeypatch.delenv(TRUSTED_ENV, raising=False)
    # huggingface_hub reads this flag once, at import. Flip the flag the
    # request path actually checks so this case does not contact the hub.
    import huggingface_hub.constants as hub_constants

    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    assert "videomae" in "untrusted-org/videomae-base"
    assert "untrusted-org/videomae-base" != PINNED_HUB_ID

    _assert_untrusted(
        lambda: create_videomae_model(
            "untrusted-org/videomae-base",
            {"play": 0, "no-play": 1},
            {0: "play", 1: "no-play"},
        )
    )


def test_cli_rejects_absolute_model_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(TRUSTED_ENV, raising=False)
    marker = tmp_path / "marker.txt"
    model_dir = tmp_path / "evil-videomae"
    _write_pickle_checkpoint(model_dir, marker)
    data_dir = _video_dataset(tmp_path)
    config_path = _training_yaml(tmp_path, str(model_dir), data_dir)
    monkeypatch.setattr(
        "sys.argv",
        ["ml_manager.train", "--config", str(config_path)],
    )

    try:
        main()
    except SystemExit as exc:
        assert exc.code not in (0, None)
        captured = capsys.readouterr()
        assert "untrusted model" in f"{captured.out}\n{captured.err}"
    except ValueError as exc:
        assert "untrusted model" in str(exc)
    else:
        pytest.fail("command-line trainer accepted an untrusted model name")
    assert not marker.exists()


def test_game_status_classifier_absolute_path_is_not_unpickled(tmp_path, monkeypatch):
    monkeypatch.delenv(TRUSTED_ENV, raising=False)
    marker = tmp_path / "marker.txt"
    model_dir = tmp_path / "videomae-infer"
    _write_pickle_checkpoint(model_dir, marker)

    _assert_untrusted(
        lambda: GameStatusClassifierModule(model_path=str(model_dir), device="cpu")
    )
    assert not marker.exists()


def test_weights_config_game_status_path_is_not_unpickled(tmp_path, monkeypatch):
    monkeypatch.delenv(TRUSTED_ENV, raising=False)
    marker = tmp_path / "marker.txt"
    model_dir = tmp_path / "videomae-infer"
    _write_pickle_checkpoint(model_dir, marker)
    weights_file = tmp_path / "weights.yaml"
    weights_file.write_text(yaml.safe_dump({"game_status": str(model_dir)}))
    config = ModelWeightsConfig.from_yaml(weights_file)
    # Same join as MLManager._init_game_state_classification.
    model_path = (Path.cwd() / config.game_status).as_posix()

    _assert_untrusted(
        lambda: GameStatusClassifierModule(model_path=model_path, device="cpu")
    )
    assert not marker.exists()


def test_training_config_object_keeps_attacker_name_until_rejection(tmp_path, monkeypatch):
    """The model name is not rewritten between the config object and the loader."""
    monkeypatch.delenv(TRUSTED_ENV, raising=False)
    marker = tmp_path / "marker.txt"
    model_dir = tmp_path / "evil-videomae"
    _write_pickle_checkpoint(model_dir, marker)
    data_dir = _video_dataset(tmp_path)
    config = VideoMAETrainingConfig(
        model={"model_name": str(model_dir), "num_classes": 2},
        dataset={"data_dir": str(data_dir)},
    )
    assert config.model.model_name == str(model_dir)
    assert os.path.isabs(config.model.model_name)

    _assert_untrusted(lambda: UnifiedTrainer(verbose=False).train(config))
    assert not marker.exists()
