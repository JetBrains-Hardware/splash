"""Immutable program files and writable per-user data, for source or release.

SPLASH_DATA_DIR selects upstream's model and thinking-key directory. Junie's
--data-dir / SPLASH_DATA also gathers downloads, temporary files and caches;
layout() gives that explicit choice priority. Runtime locks and shared Hub
pin ownership records retain their upstream locations.
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGED = (ROOT / "release.json").is_file()
# The frozen server has one executable instead of a Python interpreter.
FROZEN = bool(getattr(sys, "frozen", False))


def data_directory(value):
    """The data directory SPLASH_DATA_DIR's `value` names, ~ and ~USER
    expanded; None for no value. A relative one, or one of a user who has no
    home, is refused: the models and the thinking key would move with each
    program's working directory."""
    if not value:
        return None
    path = Path(os.path.expanduser(value))
    if not path.is_absolute():
        raise SystemExit(
            f"error: SPLASH_DATA_DIR must be an absolute path, not {value!r}"
        )
    return path


_NAMED = data_directory(os.environ.get("SPLASH_DATA_DIR"))
_SUPPORT = Path.home() / "Library/Application Support/Splash"
# The user's data, the thinking key and the models: the directory
# SPLASH_DATA_DIR names, else Application Support, where a source checkout
# keeps the key alone, its models in its tree.
DATA = _NAMED or _SUPPORT
MODELS = DATA / "models" if PACKAGED or _NAMED else ROOT / "install/models"
# The locks and serve records of the servers, which SPLASH_DATA_DIR never
# moves: every server, an upgrade (dev/tools/install.sh) and a source build see
# all of them, whatever data directory each runs with.
RUNTIME = _SUPPORT / "runtime" if PACKAGED else ROOT / "build/runtime"
# Whose each Hub cache pin is: the selection link its folder is named for
# (hub.pin_owner), recorded under that name by every models root of the user, a
# source checkout's too, so that one can tell another's that went
# (hub.release). SPLASH_DATA_DIR never moves it.
PIN_OWNERS = _SUPPORT / "pin-owners"
PYTHON = ROOT / ("python/bin/python3" if PACKAGED else ".venv/bin/python")
BINARY = ROOT / ("engine/splash" if PACKAGED else "build/splash")

DATA_VARIABLE = "SPLASH_DATA"


def program(subcommand, *arguments):
    """The command that runs one of Splash's Python programs: PYTHON with
    these arguments (interpreter options, then a script or -m module), or in
    the frozen server, which has no interpreter, this executable's
    subcommand of that name (dev/tools/frozen_server.py)."""
    if FROZEN:
        return [sys.executable, subcommand]
    return [str(PYTHON), *arguments]


@dataclass(frozen=True)
class Layout:
    """The writable directories of one data directory."""

    data: Path
    models: Path

    @property
    def hub_cache(self) -> Path:
        """Where Hub downloads go unless HF_HUB_CACHE or HF_HOME says."""
        return self.data / "huggingface"

    @property
    def temporary(self) -> Path:
        """TMPDIR of every process serving from a custom data directory: the
        SSD cache's unlinked files and the installer's scratch."""
        return self.data / "tmp"


def custom_data_dir():
    """The data directory SPLASH_DATA names, or None."""
    value = os.environ.get(DATA_VARIABLE)
    return Path(value).expanduser().absolute() if value else None


def layout(data=None) -> Layout:
    """Explicit data, SPLASH_DATA, or the upstream layout (SPLASH_DATA_DIR
    when set, otherwise the release's or source checkout's defaults)."""
    if data is None:
        data = custom_data_dir()
    if data is None:
        return Layout(DATA, MODELS)
    data = Path(data).expanduser().absolute()
    return Layout(data, data / "models")
