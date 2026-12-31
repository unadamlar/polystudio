"""Build the release downloads on Linux with Python, PyQt6, uv, zip and NSIS."""
import ast
import hashlib
import io
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from PyQt6.QtCore import QSize
from PyQt6.QtGui import QImageReader

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
PYTHONS = ROOT / "build/python"
FILES = ["manager.py", "installer.py", "benchmark.py", "usage.py", "tuning.py", "schema.py", "look.py", "llamacpp.py", "connections.py",
         "model_files.py", "profiles.py", "polystrata.py", "strata.py", "updates.py", "chat.py", "chat.html", "polystudio.svg",
          "image_engine.py", "image_catalog.py", "image_page.py", "image_setup.py", "image_tools.py", "image_select.py",
         "image_forceedit.py", "ForceEdit-LICENSE"]


def icon(path, size):
    reader = QImageReader(str(ROOT / "polystudio.svg"))
    reader.setScaledSize(QSize(size, size))
    if not reader.read().save(str(path)):
        sys.exit(f"Could not create {path}")


def bundle(folder, platform, arch, version):
    windows = platform == "windows"
    runtime = f"cpython-3.12.16-{platform}-{arch}-none"
    target = f"{arch}-pc-windows-msvc" if windows else f"{arch}-apple-darwin"
    subprocess.run(["uv", "python", "install", "--no-bin", "--install-dir", PYTHONS, runtime], check=True)
    # Studio also runs Python subprocesses for PolyStrata's catalog and setup.
    python = folder / "python"
    shutil.copytree(PYTHONS / runtime, python, symlinks=True)
    if windows:
        (python / "python").unlink(missing_ok=True)  # uv's host-only symlink
    else:
        # uv records its installation path. The app can move anywhere.
        config = next((python / "lib/python3.12").glob("_sysconfigdata*.py"))
        data = config.read_text()
        prefix = ast.literal_eval(data.split("=", 1)[1].strip())["prefix"]
        config.write_text("import sys\n" + data.replace(prefix, '" + sys.base_prefix + "'))
    site = python / ("Lib/site-packages" if windows else "lib/python3.12/site-packages")
    subprocess.run(["uv", "pip", "install", "--target", site, "--python-version", "3.12",
                    "--python-platform", target, "--only-binary", ":all:", "PyQt6", "PyQt6-WebEngine",
                    "psutil", "certifi", "PyYAML"], check=True)
    shutil.rmtree(site / "bin", ignore_errors=True)  # Qt developer scripts point to the build machine
    shutil.rmtree(site / "PyQt6/Qt6/qml")
    (folder / "VERSION").write_text(f"v{version}\n")
    for name in FILES:
        shutil.copy2(ROOT / name, folder)


def windows(work, version):
    app = work / "app"
    bundle(app, "windows", "x86_64", version)
    icon(app / "PolyStudio.ico", 256)
    output = work / "PolyStudio-Windows-x64-Setup.exe"
    subprocess.run(["makensis", "-V2", "-NOCD", f"-DOUTPUT={output}", f"-DVERSION={version}",
                    ROOT / "packaging/windows.nsi"], cwd=work, check=True)
    return output.replace(DIST / output.name)


def mac(work, version, arch, label):
    app = work / label / "PolyStudio.app"
    contents = app / "Contents"
    resources = contents / "Resources"
    bundle(resources, "macos", arch, version)
    icon(resources / "PolyStudio.icns", 1024)
    (contents / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleName": "PolyStudio",
        "CFBundleExecutable": "PolyStudio",
        "CFBundlePackageType": "APPL",
        "CFBundleIdentifier": "io.github.unadamlar.PolyStudio",
        "CFBundleIconFile": "PolyStudio.icns",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
    }))
    launcher = contents / "MacOS/PolyStudio"
    launcher.parent.mkdir()
    launcher.write_text("""#!/bin/sh
cd "$(dirname "$0")/../Resources" || exit 1
export SSL_CERT_FILE="$PWD/python/lib/python3.12/site-packages/certifi/cacert.pem"
exec "$PWD/python/bin/python3.12" -I -B "$PWD/manager.py"
""")
    launcher.chmod(0o755)
    output = DIST / f"PolyStudio-macOS-{label}.zip"
    subprocess.run(["zip", "-qry", work / f"{label}.zip", app.name], cwd=app.parent, check=True)
    return (work / f"{label}.zip").replace(output)


def linux(version):
    output = DIST / "PolyStudio-Linux.tar.gz"
    with tarfile.open(output, "w:gz") as archive:
        stamp = tarfile.TarInfo("PolyStudio/VERSION")
        data = f"v{version}\n".encode()
        stamp.size = len(data)
        archive.addfile(stamp, io.BytesIO(data))
        for name in [*FILES, "install.sh", "README.md", "docs/reference.md",
                     "screenshots/main.png", "screenshots/benchmarks.png"]:
            archive.add(ROOT / name, f"PolyStudio/{name}")
    return output


if __name__ == "__main__":
    version = sys.argv[1].removeprefix("v") if len(sys.argv) == 2 else "0.0.0"
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        sys.exit("Expected a version like v1.2.3")
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST) as tmp:
        work = Path(tmp)
        assets = [windows(work, version), mac(work, version, "aarch64", "Apple-Silicon"),
                  mac(work, version, "x86_64", "Intel"), linux(version)]
    with (DIST / "SHA256SUMS").open("w") as sums:
        for path in assets:
            print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, sep="  ", file=sums)
