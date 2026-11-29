"""Import bootstrap for the security tests.

The repository root is the ``ml_manager`` package (its modules use relative
imports), but the directory name is not a valid Python identifier. Tests load
that package from the checkout without executing ``ml_manager/__init__.py``,
which imports every model wrapper. ``models/__init__.py`` is also skipped so
the VideoMAE classifier can be imported on its own.

``settings/weights_config.py`` imports ``BaseSettings`` from ``pydantic_settings``.
On pydantic 1, which this package still allows, that class lives on ``pydantic``.
"""

import sys
import types
from pathlib import Path

import pydantic
import supervision

ROOT = Path(__file__).resolve().parents[1]


def _install_supervision_names() -> None:
    """YOLOModule imports annotators this supervision build does not export.

    The VideoMAE path never constructs them. The names only have to exist so
    the package can be imported.
    """
    for name in ("BoxAnnotator", "MaskAnnotator", "VertexAnnotator"):
        if not hasattr(supervision, name):
            setattr(supervision, name, type(name, (), {}))


def _install_pydantic_settings_shim() -> None:
    try:
        import pydantic_settings  # noqa: F401
    except Exception:
        module = types.ModuleType("pydantic_settings")
        module.BaseSettings = pydantic.BaseSettings
        sys.modules["pydantic_settings"] = module


def _package(name: str, path: Path) -> None:
    if name in sys.modules and getattr(sys.modules[name], "__path__", None):
        return
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    sys.modules[name] = module


_install_supervision_names()
_install_pydantic_settings_shim()
_package("ml_manager", ROOT)
_package("ml_manager.models", ROOT / "models")
