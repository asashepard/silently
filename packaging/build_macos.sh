#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ "${SILENTLY_USE_CURRENT_PYTHON:-0}" = "1" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
else
  VENV_DIR="$ROOT_DIR/build/venv"
  if [ ! -x "$VENV_DIR/bin/python" ]; then
    python3 -m venv "$VENV_DIR"
  fi
  PYTHON_BIN="$VENV_DIR/bin/python"
  "$PYTHON_BIN" -m pip install --upgrade pip
  "$PYTHON_BIN" -m pip install -r requirements.txt pyinstaller pywebview pystray pillow
  "$PYTHON_BIN" -m pip install -e . --no-deps
fi

if [ -f "silently/desktop/icons.py" ]; then
  echo "Generating application icons..."
  "$PYTHON_BIN" -m silently.desktop.icons
fi

rm -rf dist/Silently dist/Silently.app dist/Silently-macOS.dmg build/Silently

APP_VERSION="$("$PYTHON_BIN" -c "import pathlib, re; t = pathlib.Path('silently/__init__.py').read_text(encoding='utf-8'); m = re.search(r'__version__\s*=\s*[\x22\x27]([^\x22\x27]+)[\x22\x27]', t); print(m.group(1).strip() if m else '0.1.0')")"
echo "Building Silently.app v${APP_VERSION} with PyInstaller..."
"$PYTHON_BIN" -m PyInstaller packaging/silently.spec --noconfirm --clean

IDENTITY="${APPLE_SIGN_IDENTITY:--}"
ENTITLEMENTS="$ROOT_DIR/packaging/entitlements.plist"
echo "Codesigning Silently.app (identity: $IDENTITY)..."
if [ "$IDENTITY" = "-" ]; then
  codesign --force --deep --entitlements "$ENTITLEMENTS" --sign - dist/Silently.app
else
  while IFS= read -r -d '' bin_file; do
    codesign --force --options runtime --timestamp --sign "$IDENTITY" "$bin_file"
  done < <(find dist/Silently.app -type f \( -name "*.dylib" -o -name "*.so" \) -print0)
  codesign --force --deep --options runtime --timestamp --entitlements "$ENTITLEMENTS" --sign "$IDENTITY" dist/Silently.app
fi

SELF_TEST_FILE="${SILENTLY_SELF_TEST_FILE:-$ROOT_DIR/build/self_test.txt}"
mkdir -p "$(dirname "$SELF_TEST_FILE")"
rm -f "$SELF_TEST_FILE"
echo "Running self-test on signed Silently.app..."
SILENTLY_SELF_TEST_FILE="$SELF_TEST_FILE" dist/Silently.app/Contents/MacOS/Silently --self-test
if ! grep -q "SELF_TEST_OK" "$SELF_TEST_FILE"; then
  echo "ERROR: SELF_TEST_OK marker not found in $SELF_TEST_FILE" >&2
  exit 1
fi
cat "$SELF_TEST_FILE"

STAGING="$(mktemp -d)"
cleanup() {
  rm -rf "$STAGING"
}
trap cleanup EXIT

cp -R dist/Silently.app "$STAGING/Silently.app"
ln -s /Applications "$STAGING/Applications"

echo "Creating dist/Silently-macOS.dmg..."
mkdir -p dist
hdiutil create -volname "Silently" -srcfolder "$STAGING" -ov -format UDZO dist/Silently-macOS.dmg

if [ "$IDENTITY" != "-" ] && [ -n "${APPLE_ID:-}" ] && [ -n "${APPLE_TEAM_ID:-}" ] && [ -n "${APPLE_APP_PASSWORD:-}" ]; then
  codesign --force --timestamp --sign "$IDENTITY" dist/Silently-macOS.dmg
  echo "Submitting Silently-macOS.dmg for notarization..."
  xcrun notarytool submit dist/Silently-macOS.dmg \
    --apple-id "$APPLE_ID" \
    --team-id "$APPLE_TEAM_ID" \
    --password "$APPLE_APP_PASSWORD" \
    --wait
  xcrun stapler staple dist/Silently-macOS.dmg
fi

ls -lh dist/Silently-macOS.dmg
echo "macOS build complete: $ROOT_DIR/dist/Silently-macOS.dmg"
