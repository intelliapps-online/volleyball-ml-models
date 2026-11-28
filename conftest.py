"""Keep pytest from importing the repository root as a test package.

The checkout directory is not a valid Python package name, and its
``__init__.py`` uses relative imports. Pytest 8 walks parents up to the
rootdir, treats that directory as a package, and imports it during setup.
Cutting collection off at ``tests`` leaves the product package unloaded.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parent


def pytest_configure(config) -> None:
    config.pluginmanager._confcutdir = _ROOT / "tests"
