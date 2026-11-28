"""Resume must not unpickle a checkpoint the operator did not name.

`UnifiedTrainer.train_yolo(..., resume=True)` currently walks every `*.pt` under
the output directory, at any depth, and passes the newest one to
`YOLO.train(resume=...)`. Ultralytics loads that path with `torch.load`
(`weights_only=False` unless `ULTRALYTICS_SAFE_LOAD` is set), so a file dropped
into the output tree runs as the training user.

These tests fail while that selection is in place and pass once resume loads
only the canonical checkpoint `weights/last.pt` inside the run directory (or
refuses to resume) and does not deserialize any other `.pt`. The oracle is a
side effect of unpickling, so a fix that checks a path and then opens a
different file, or that looks the tree up again between the check and the
load, still fails.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import os
import sys
import time
import types
from pathlib import Path

import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]


def _install_missing_stub(name: str, **attrs: object) -> None:
    """Provide an import stub only when a module is not installed.

    VideoMAE helpers import optional training libraries at import time. The
    resume path under test does not call them.
    """
    if name in sys.modules:
        return
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        spec = None
    if spec is not None:
        return
    parent_name, _, child = name.rpartition(".")
    if parent_name:
        _install_missing_stub(parent_name)
    module = types.ModuleType(name)
    module.__package__ = name
    module.__path__ = []
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    if parent_name:
        setattr(sys.modules[parent_name], child, module)


def _load_trainer():
    for module_name, attrs in {
        "pandas": {},
        "seaborn": {},
        "sklearn.metrics": {
            "confusion_matrix": None,
            "precision_recall_fscore_support": None,
            "accuracy_score": None,
        },
        "pytorchvideo.data": {},
        "pytorchvideo.transforms": {
            "ApplyTransformToKey": None,
            "UniformTemporalSubsample": None,
            "Normalize": None,
        },
        "transformers": {
            "VideoMAEForVideoClassification": None,
            "VideoMAEImageProcessor": None,
            "TrainingArguments": None,
            "Trainer": None,
        },
    }.items():
        _install_missing_stub(module_name, **attrs)

    package = "volleyball_ml_models"
    if package not in sys.modules:
        pkg = types.ModuleType(package)
        pkg.__path__ = [str(ROOT)]
        pkg.__package__ = package
        sys.modules[package] = pkg
    return importlib.import_module(f"{package}.training.trainer")


trainer_module = _load_trainer()
UnifiedTrainer = trainer_module.UnifiedTrainer
YOLOTrainingConfig = trainer_module.YOLOTrainingConfig


def _plant(path: Path, marker: Path) -> None:
    """Write a checkpoint whose unpickling records that this file was loaded."""

    class _Plant:
        def __reduce__(self):
            destination = repr(str(marker))
            source = repr(str(path))
            expression = (
                "__import__('pathlib').Path("
                + destination
                + ").write_text("
                + source
                + ") or 0"
            )
            return (eval, (expression,))

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_Plant(), path)


def _benign(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": 0}, path)


def _touch(path: Path, when: float) -> None:
    os.utime(path, (when, when))


def _dataset(root: Path) -> Path:
    data = root / "dataset"
    (data / "labels").mkdir(parents=True)
    for split in ("train", "val"):
        image = data / "images" / split / "frame.jpg"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"\xff\xd8\xff\xd9")
    return data


def _config(save_dir: Path, data: Path) -> YOLOTrainingConfig:
    return YOLOTrainingConfig(
        dataset={"data": str(data)},
        model={"size": "n", "type": "detect", "batch": 4, "epochs": 1},
        output={"save_dir": str(save_dir)},
        hardware={"device": "cpu", "workers": 0},
    )


def _resume(config: YOLOTrainingConfig, entry: str, config_path: Path | None = None) -> bool:
    trainer = UnifiedTrainer(verbose=False)
    if entry == "train_yolo":
        return trainer.train_yolo(config, resume=True)
    if entry == "train":
        return trainer.train(config, resume=True)
    if entry == "cli":
        assert config_path is not None
        dumped = config.model_dump(mode="json")
        config_path.write_text(yaml.safe_dump(dumped), encoding="utf-8")
        from volleyball_ml_models.train import main

        previous = sys.argv
        sys.argv = ["train", "--config", str(config_path), "--resume"]
        try:
            main()
        except SystemExit as exc:
            return exc.code in (0, None)
        finally:
            sys.argv = previous
        return False
    raise AssertionError(entry)


@pytest.fixture(scope="session", autouse=True)
def _cache_base_yolo_weights(tmp_path_factory):
    """Cache the base model `train_yolo` constructs before it reads resume."""
    from ultralytics.utils import SETTINGS
    from ultralytics.utils.downloads import attempt_download_asset

    cache = tmp_path_factory.mktemp("yolo-base")
    previous = os.getcwd()
    os.chdir(cache)
    try:
        downloaded = Path(attempt_download_asset("yolov8n.pt")).resolve()
    finally:
        os.chdir(previous)
    destination = Path(SETTINGS["weights_dir"]) / "yolov8n.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(downloaded.read_bytes())


def _assert_not_unpickled(marker: Path, result: bool) -> None:
    loaded = marker.read_text(encoding="utf-8") if marker.exists() else ""
    assert not marker.exists(), (
        f"resume unpickled {loaded} (train returned {result}). "
        "Only weights/last.pt inside the run directory may be loaded, and no other "
        ".pt under the output tree may be deserialized."
    )


def test_train_yolo_resume_skips_newer_nested_checkpoint(tmp_path: Path) -> None:
    save_dir = tmp_path / "runs" / "train"
    marker = tmp_path / "executed.txt"
    now = time.time()
    legitimate = save_dir / "weights" / "last.pt"
    planted = save_dir / "shared" / "incoming" / "evil.pt"
    _benign(legitimate)
    _plant(planted, marker)
    _touch(legitimate, now - 3600)
    _touch(planted, now + 30)

    result = _resume(_config(save_dir, _dataset(tmp_path)), "train_yolo")
    _assert_not_unpickled(marker, result)


def test_train_yolo_resume_skips_newer_weights_best(tmp_path: Path) -> None:
    save_dir = tmp_path / "runs" / "train"
    marker = tmp_path / "executed.txt"
    now = time.time()
    legitimate = save_dir / "weights" / "last.pt"
    planted = save_dir / "weights" / "best.pt"
    _benign(legitimate)
    _plant(planted, marker)
    _touch(legitimate, now - 3600)
    _touch(planted, now + 30)

    result = _resume(_config(save_dir, _dataset(tmp_path)), "train_yolo")
    _assert_not_unpickled(marker, result)


def test_train_yolo_resume_skips_symlink_outside_tree(tmp_path: Path) -> None:
    save_dir = tmp_path / "runs" / "train"
    marker = tmp_path / "executed.txt"
    now = time.time()
    legitimate = save_dir / "weights" / "last.pt"
    outside = tmp_path / "outside" / "payload.pt"
    link = save_dir / "drop" / "link.pt"
    _benign(legitimate)
    _plant(outside, marker)
    link.parent.mkdir(parents=True)
    link.symlink_to(outside)
    _touch(legitimate, now - 3600)
    _touch(outside, now + 30)

    result = _resume(_config(save_dir, _dataset(tmp_path)), "train_yolo")
    _assert_not_unpickled(marker, result)


def test_train_yolo_resume_skips_nested_last_pt(tmp_path: Path) -> None:
    save_dir = tmp_path / "runs" / "train"
    marker = tmp_path / "executed.txt"
    now = time.time()
    legitimate = save_dir / "weights" / "last.pt"
    planted = save_dir / "other" / "weights" / "last.pt"
    _benign(legitimate)
    _plant(planted, marker)
    _touch(legitimate, now - 3600)
    _touch(planted, now + 30)

    result = _resume(_config(save_dir, _dataset(tmp_path)), "train_yolo")
    _assert_not_unpickled(marker, result)


def test_train_yolo_resume_skips_last_pt_outside_weights(tmp_path: Path) -> None:
    save_dir = tmp_path / "runs" / "train"
    marker = tmp_path / "executed.txt"
    now = time.time()
    legitimate = save_dir / "weights" / "last.pt"
    planted = save_dir / "last.pt"
    _benign(legitimate)
    _plant(planted, marker)
    _touch(legitimate, now - 3600)
    _touch(planted, now + 30)

    result = _resume(_config(save_dir, _dataset(tmp_path)), "train_yolo")
    _assert_not_unpickled(marker, result)


def test_train_yolo_resume_skips_when_only_planted_file_exists(tmp_path: Path) -> None:
    save_dir = tmp_path / "runs" / "train"
    marker = tmp_path / "executed.txt"
    planted = save_dir / "nested" / "only.pt"
    _plant(planted, marker)
    _touch(planted, time.time() + 30)

    result = _resume(_config(save_dir, _dataset(tmp_path)), "train_yolo")
    _assert_not_unpickled(marker, result)


def test_default_output_dir_resume_skips_planted_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "executed.txt"
    now = time.time()
    save_dir = tmp_path / "runs" / "train"
    legitimate = save_dir / "weights" / "last.pt"
    planted = save_dir / "incoming" / "evil.pt"
    _benign(legitimate)
    _plant(planted, marker)
    _touch(legitimate, now - 3600)
    _touch(planted, now + 30)

    config = YOLOTrainingConfig(
        dataset={"data": str(_dataset(tmp_path))},
        model={"size": "n", "type": "detect", "batch": 4, "epochs": 1},
        hardware={"device": "cpu", "workers": 0},
    )
    assert config.output.save_dir == "runs/train"
    result = _resume(config, "train_yolo")
    _assert_not_unpickled(marker, result)


def test_train_dispatcher_resume_skips_newer_nested_checkpoint(tmp_path: Path) -> None:
    save_dir = tmp_path / "runs" / "train"
    marker = tmp_path / "executed.txt"
    now = time.time()
    legitimate = save_dir / "weights" / "last.pt"
    planted = save_dir / "shared" / "evil.pt"
    _benign(legitimate)
    _plant(planted, marker)
    _touch(legitimate, now - 3600)
    _touch(planted, now + 30)

    result = _resume(_config(save_dir, _dataset(tmp_path)), "train")
    _assert_not_unpickled(marker, result)


def test_cli_resume_flag_skips_newer_nested_checkpoint(tmp_path: Path) -> None:
    save_dir = tmp_path / "runs" / "train"
    marker = tmp_path / "executed.txt"
    now = time.time()
    legitimate = save_dir / "weights" / "last.pt"
    planted = save_dir / "shared" / "evil.pt"
    _benign(legitimate)
    _plant(planted, marker)
    _touch(legitimate, now - 3600)
    _touch(planted, now + 30)

    result = _resume(
        _config(save_dir, _dataset(tmp_path)),
        "cli",
        config_path=tmp_path / "yolo.yaml",
    )
    _assert_not_unpickled(marker, result)
