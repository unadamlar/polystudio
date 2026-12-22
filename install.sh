#!/bin/sh
# Adds PolyStudio to this user's app menu (no root needed). Run it again after moving this folder.
set -e
here=$(cd "$(dirname "$0")" && pwd)

if ! python3 -c 'import PyQt6.QtWidgets, psutil' 2>/dev/null; then
    echo "PyQt6 or psutil is missing. Install them, then run this again:"
    echo "  Arch, CachyOS, Manjaro:  sudo pacman -S python-pyqt6 python-psutil"
    echo "  Debian, Ubuntu, Mint:    sudo apt install python3-pyqt6 python3-psutil"
    echo "  Fedora:                  sudo dnf install python3-pyqt6 python3-psutil"
    echo "  openSUSE:                sudo zypper install python3-PyQt6 python3-psutil"
    echo "  anything else:           pip install --user PyQt6 psutil"
    exit 1
fi

if ! python3 -c 'import yaml' 2>/dev/null; then
    echo "Optional: install PyYAML for one-click Hermes setup. You can also copy the settings."
fi

data=${XDG_DATA_HOME:-$HOME/.local/share}
mkdir -p "$data/icons/hicolor/scalable/apps" "$data/applications"
cp "$here/polystudio.svg" "$data/icons/hicolor/scalable/apps/polystrata-studio.svg"
cat > "$data/applications/polystrata-studio.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=PolyStudio
Comment=Run and benchmark local models with llama.cpp and PolyStrata
Exec=python3 "$here/manager.py"
Icon=polystrata-studio
Categories=Utility;
Terminal=false
EOF
command -v kbuildsycoca6 >/dev/null 2>&1 && kbuildsycoca6 >/dev/null 2>&1 || true
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$data/applications" 2>/dev/null || true
echo "Installed: \"PolyStudio\" is in the app menu (runs $here/manager.py)."
