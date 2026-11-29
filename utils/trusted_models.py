"""
Trusted loading of VideoMAE checkpoints.

A model name is accepted only when it is the pinned Hugging Face repository or a
real directory inside the folder named by the ``VOLLEYBALL_TRUSTED_MODELS``
environment variable. Weights are read from ``model.safetensors`` only, so a
checkpoint is never unpickled.

Local directories are opened once, component by component, without following
symlinks, and every file is read through that open directory. Transformers is
handed parsed objects rather than a path, so it never resolves the model name
itself.
"""

import json
import os
import stat
from pathlib import Path, PurePath
from typing import Any, Dict, NamedTuple, Optional, Tuple

import torch
from transformers import VideoMAEConfig, VideoMAEForVideoClassification, VideoMAEImageProcessor

TRUSTED_MODELS_ENV = "VOLLEYBALL_TRUSTED_MODELS"
PINNED_HUB_MODEL = "MCG-NJU/videomae-base"
PINNED_HUB_REVISION = "dc740ceda42fce44faed2ea03c6d447db72f6af9"

CONFIG_FILE = "config.json"
PROCESSOR_FILE = "preprocessor_config.json"
WEIGHTS_FILE = "model.safetensors"
REQUIRED_FILES = (CONFIG_FILE, PROCESSOR_FILE, WEIGHTS_FILE)
PICKLE_WEIGHTS_FILES = ("pytorch_model.bin", "pytorch_model.bin.index.json")

_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_SUPPORTS_DIR_FD = (
    hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
    and os.open in os.supports_dir_fd
    and os.listdir in os.supports_fd
)


class UntrustedModelError(ValueError):
    """Raised when a model name is not an allowed source of VideoMAE weights."""

    def __init__(self, model_name: str, reason: str):
        super().__init__(f"Refusing to load untrusted model {model_name!r}: {reason}")
        self.model_name = model_name


class VideoMAECheckpoint(NamedTuple):
    """A VideoMAE checkpoint read from a trusted source."""

    name: str
    config: Dict[str, Any]
    processor_config: Dict[str, Any]
    state_dict: Dict[str, torch.Tensor]


def load_videomae_checkpoint(model_name: str) -> VideoMAECheckpoint:
    """
    Read a VideoMAE checkpoint from the pinned hub repository or a trusted directory.

    Args:
        model_name: ``MCG-NJU/videomae-base``, or a directory inside
            ``VOLLEYBALL_TRUSTED_MODELS`` given as an absolute path or relative to it

    Returns:
        The parsed configuration, processor configuration and safetensors weights

    Raises:
        UntrustedModelError: If the name is not an allowed source or the files are unusable
    """
    name = str(model_name)
    if name == PINNED_HUB_MODEL:
        files = _read_pinned_hub_files()
    else:
        root, parts = _resolve_inside_trusted_root(name)
        if _SUPPORTS_DIR_FD:
            files = _read_directory_by_fd(name, root, parts)
        else:
            files = _read_directory_by_path(name, root, parts)
    return _parse_checkpoint(name, files)


def build_videomae_processor(checkpoint: VideoMAECheckpoint) -> VideoMAEImageProcessor:
    """Create the image processor stored in a trusted checkpoint."""
    return VideoMAEImageProcessor.from_dict(dict(checkpoint.processor_config))


def build_videomae_model(
    checkpoint: VideoMAECheckpoint,
    label2id: Optional[Dict[str, int]] = None,
    id2label: Optional[Dict[int, str]] = None,
    ignore_mismatched_sizes: bool = False,
) -> VideoMAEForVideoClassification:
    """Create a video classification model from a trusted checkpoint."""
    overrides: Dict[str, Any] = {}
    if label2id is not None:
        overrides["label2id"] = label2id
    if id2label is not None:
        overrides["id2label"] = id2label
    config = VideoMAEConfig.from_dict(dict(checkpoint.config), **overrides)
    return VideoMAEForVideoClassification.from_pretrained(
        None,
        config=config,
        state_dict=checkpoint.state_dict,
        ignore_mismatched_sizes=ignore_mismatched_sizes,
    )


def _read_pinned_hub_files() -> Dict[str, bytes]:
    from huggingface_hub import hf_hub_download

    files = {}
    for filename in REQUIRED_FILES:
        path = hf_hub_download(PINNED_HUB_MODEL, filename, revision=PINNED_HUB_REVISION)
        with open(path, "rb") as handle:
            files[filename] = handle.read()
    return files


def _resolve_inside_trusted_root(name: str) -> Tuple[Path, Tuple[str, ...]]:
    root_setting = os.environ.get(TRUSTED_MODELS_ENV)
    if not root_setting:
        raise UntrustedModelError(
            name,
            f"only {PINNED_HUB_MODEL!r} or a directory inside {TRUSTED_MODELS_ENV} can be loaded, "
            f"and {TRUSTED_MODELS_ENV} is not set",
        )
    if ".." in PurePath(name).parts:
        raise UntrustedModelError(name, "parent-directory segments are not allowed")

    root = Path(os.path.abspath(os.path.expanduser(root_setting)))
    candidate = PurePath(name)
    if candidate.is_absolute():
        relative = None
        for base in (root, Path(os.path.realpath(root))):
            try:
                relative = candidate.relative_to(base)
                break
            except ValueError:
                continue
        if relative is None:
            raise UntrustedModelError(name, f"it is not inside {TRUSTED_MODELS_ENV} ({root})")
    else:
        relative = candidate

    if relative.drive or relative.root:
        raise UntrustedModelError(name, f"it is not inside {TRUSTED_MODELS_ENV} ({root})")
    return root, tuple(part for part in relative.parts if part not in ("", "."))


def _read_directory_by_fd(name: str, root: Path, parts: Tuple[str, ...]) -> Dict[str, bytes]:
    try:
        dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC)
    except OSError:
        raise UntrustedModelError(name, f"{TRUSTED_MODELS_ENV} ({root}) is not a readable directory")

    try:
        for part in parts:
            try:
                child_fd = os.open(
                    part,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC,
                    dir_fd=dir_fd,
                )
            except OSError:
                raise UntrustedModelError(
                    name,
                    f"{part!r} is not a real directory inside {TRUSTED_MODELS_ENV} ({root}); "
                    "symlinks are not followed",
                )
            os.close(dir_fd)
            dir_fd = child_fd

        _reject_pickle_weights(name, os.listdir(dir_fd))
        return {filename: _read_file_at(name, dir_fd, filename) for filename in REQUIRED_FILES}
    finally:
        os.close(dir_fd)


def _read_file_at(name: str, dir_fd: int, filename: str) -> bytes:
    try:
        file_fd = os.open(
            filename,
            os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | _O_CLOEXEC,
            dir_fd=dir_fd,
        )
    except FileNotFoundError:
        raise UntrustedModelError(name, f"it has no {filename}")
    except OSError:
        raise UntrustedModelError(name, f"{filename} is not a regular file")

    with os.fdopen(file_fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise UntrustedModelError(name, f"{filename} is not a regular file")
        return handle.read()


def _read_directory_by_path(name: str, root: Path, parts: Tuple[str, ...]) -> Dict[str, bytes]:
    # Platforms without dir_fd support (Windows). Files are still parsed as JSON and
    # safetensors only, so a swapped path cannot lead to unpickling.
    if not root.is_dir():
        raise UntrustedModelError(name, f"{TRUSTED_MODELS_ENV} ({root}) is not a readable directory")

    current = root
    for part in parts:
        current = current / part
        if current.is_symlink() or not current.is_dir():
            raise UntrustedModelError(
                name,
                f"{part!r} is not a real directory inside {TRUSTED_MODELS_ENV} ({root}); "
                "symlinks are not followed",
            )

    _reject_pickle_weights(name, os.listdir(current))
    files = {}
    for filename in REQUIRED_FILES:
        path = current / filename
        if not path.exists() and not path.is_symlink():
            raise UntrustedModelError(name, f"it has no {filename}")
        if path.is_symlink() or not path.is_file():
            raise UntrustedModelError(name, f"{filename} is not a regular file")
        files[filename] = path.read_bytes()
    return files


def _reject_pickle_weights(name: str, entries) -> None:
    found = sorted(set(entries).intersection(PICKLE_WEIGHTS_FILES))
    if found:
        raise UntrustedModelError(
            name,
            f"it contains a PyTorch pickle checkpoint ({', '.join(found)}); "
            f"only {WEIGHTS_FILE} weights are loaded",
        )


def _parse_checkpoint(name: str, files: Dict[str, bytes]) -> VideoMAECheckpoint:
    from safetensors.torch import load as load_safetensors

    parsed = {}
    for filename in (CONFIG_FILE, PROCESSOR_FILE):
        try:
            value = json.loads(files[filename])
        except ValueError:
            raise UntrustedModelError(name, f"{filename} is not valid JSON")
        if not isinstance(value, dict):
            raise UntrustedModelError(name, f"{filename} is not a JSON object")
        parsed[filename] = value

    try:
        state_dict = load_safetensors(files[WEIGHTS_FILE])
    except Exception:
        raise UntrustedModelError(name, f"{WEIGHTS_FILE} is not a valid safetensors file")

    return VideoMAECheckpoint(
        name=name,
        config=parsed[CONFIG_FILE],
        processor_config=parsed[PROCESSOR_FILE],
        state_dict=state_dict,
    )
