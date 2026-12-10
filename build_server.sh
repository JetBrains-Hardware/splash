#!/usr/bin/env bash
set -euo pipefail

# Freeze the launcher, the server and the native engine into a
# self-contained tar.gz.
#
#   Output:  dist/splash-server-<version>-macos-arm64.tar.gz
#   Run:     splash-server/splash-server --model <owner/repo or DIR> [splash serve args]
#
# Takes the arguments of `splash serve` (install/launcher.py): installs the
# model under the data directory, then serves it with the bundled engine.
# Models are not bundled.
#
# Extra make arguments, such as METAL=... METALLIB=... for a Metal toolchain
# xcrun does not find, pass through MAKEFLAGS.
#
#   --skip-device-check  Do not run the bundled engine's device-check. The
#                        packaging itself needs no GPU, so a machine without
#                        a supported one (a VM, a CI runner) can still build;
#                        the bundle is then unproven on real hardware.

SKIP_DEVICE_CHECK=0
for argument in "$@"; do
  case "$argument" in
  --skip-device-check) SKIP_DEVICE_CHECK=1 ;;
  *)
    echo "error: unknown option $argument (only --skip-device-check)" >&2
    exit 64
    ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

NAME="splash-server"
VERSION="$(git describe --tags --always --dirty)"
ARCHIVE="$SCRIPT_DIR/dist/$NAME-$VERSION-macos-arm64.tar.gz"

# The engine and its shader library, built as `make all` builds them for the
# source checkout. The engine opens splash.metallib beside its own executable.
make platform-check
make -j4 all

# Deleted after the archive is built; a failed build leaves it for inspection.
BUILD_DIR="$(mktemp -d -t "build-$NAME")"
PYTHON="$BUILD_DIR/.venv/bin/python"

# uv installs a managed CPython; Splash supports 3.12 to 3.14.
UV_PYTHON_INSTALL_DIR="$BUILD_DIR/.python" \
  uv venv --managed-python --python 3.13 "$BUILD_DIR/.venv"
uv pip install --python "$PYTHON" -r install/requirements.txt pyinstaller

# The launcher takes its release layout (the engine under engine/, data under
# the user's Application Support, no source build) from this file's presence.
echo "{\"version\": \"$VERSION\"}" > "$BUILD_DIR/release.json"

# PyInstaller follows every import statement, including those inside function
# bodies. These are the files it cannot see that way.
HIDDEN_DEPS=(
  # The engine and its shader library, kept together (see above).
  --add-binary "$SCRIPT_DIR/build/splash:engine"
  --add-data "$SCRIPT_DIR/build/splash.metallib:engine"
  # server.py reads the chat page, its assets and the icon beside itself.
  --add-data "$SCRIPT_DIR/server/chat.html:server"
  --add-data "$SCRIPT_DIR/server/chat-assets:server/chat-assets"
  --add-data "$SCRIPT_DIR/server/favicon.svg:server"
  # GGUF preparation hashes the adapter's source file to invalidate derived
  # metadata when it changes. PyInstaller imports the module but does not keep
  # its .py file on disk without this explicit data entry.
  --add-data "$SCRIPT_DIR/install/gguf.py:install"
  # The entry point imports the launcher, the installer and the server by
  # package name, and they import their siblings relatively; collect them
  # all.
  --collect-submodules server
  --collect-submodules install
  --add-data "$BUILD_DIR/release.json:."
  # llguidance/__init__.py does `__version__ = version("llguidance")` at
  # import time, so it needs its .dist-info, not only its code.
  --copy-metadata llguidance
)

# The host-step Metal library is optional when that kernel cannot compile.
# Keep it beside splash.metallib when it was built, as the normal release does.
if test -f "$SCRIPT_DIR/build/host-step.metallib"; then
  HIDDEN_DEPS+=(--add-data "$SCRIPT_DIR/build/host-step.metallib:engine")
fi

# --noupx: UPX breaks macOS binaries; PyInstaller uses it if present (upx#601).
# --paths: the entry point imports `server` and `install` from the checkout root.
# pushd: PyInstaller writes dist/, build/ and the spec into the cwd.
pushd "$BUILD_DIR"
"$PYTHON" -m PyInstaller \
  --onedir --name "$NAME" \
  --noupx \
  --console --target-arch arm64 \
  --paths "$SCRIPT_DIR" \
  "${HIDDEN_DEPS[@]}" \
  "$SCRIPT_DIR/dev/tools/frozen_server.py"
popd

BUNDLE="$BUILD_DIR/dist/$NAME"
"$BUNDLE/$NAME" --help >/dev/null
test -f "$BUNDLE/_internal/install/gguf.py"
# The engine starts from its bundled location and finds its shader library.
if test "$SKIP_DEVICE_CHECK" = 1; then
  echo "Skipping device-check (--skip-device-check)"
else
  "$BUNDLE/_internal/engine/splash" device-check
fi

mkdir -p "$(dirname "$ARCHIVE")"
tar -czf "$ARCHIVE" -C "$BUILD_DIR/dist" "$NAME"

# pushd: keeps the path inside the .sha256 file relative.
pushd "$(dirname "$ARCHIVE")"
shasum -a 256 "$(basename "$ARCHIVE")" | tee "$(basename "$ARCHIVE").sha256"
popd

rm -rf "$BUILD_DIR"
echo "Built $ARCHIVE"
