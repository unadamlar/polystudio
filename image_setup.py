"""Find existing ComfyUI folders or install a separate copy for Studio."""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path

import psutil
from PyQt6.QtCore import QStandardPaths, Qt, pyqtSignal
from PyQt6.QtWidgets import QDialog, QPlainTextEdit, QPushButton, QVBoxLayout

from installer import NO_WINDOW, Background

REVISION = "b1236404b5548be324833da7504bf4152eface82"
SHA256 = "9ec4a04c495e94120112eec53fe143087f9dd970df64dae56e17b0c49cef0dec"
PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"


def managed_folder():
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    return Path(base) / "PolyStudio" / "ComfyUI"


def python_for(folder):
    for base in (folder, folder.parent):
        for sub in (".venv", "venv", "env", "python_embeded", "python_embedded"):
            path = base / sub / ("python.exe" if sub.startswith("python") else PYTHON)
            if path.is_file():
                return str(path)
    return ""


def search_roots():
    if os.name == "nt":
        return [Path(d.mountpoint) for d in psutil.disk_partitions() if "cdrom" not in d.opts]
    return [Path.home(), *(Path(p) for p in ("/opt", "/srv", "/mnt", "/media", "/run/media", "/Volumes", "/Applications"))]


def find_comfy(roots, report, stopped):
    found = []
    skip = {".git", ".snapshots", ".cache", "Trash", "node_modules", "__pycache__", "venv", ".venv", "site-packages"}
    for top in roots:
        if not top.is_dir():
            continue
        report(f"Searching {top}…")
        for root, dirs, files in os.walk(top):
            if stopped():
                raise InterruptedError
            if "main.py" in files and "folder_paths.py" in files and "comfy" in dirs:
                report(root)
                found.append(Path(root))
                dirs.clear()
            else:
                dirs[:] = [d for d in dirs if d not in skip]
    return found


def install_comfy(folder, report, stopped):
    if folder.exists():
        raise FileExistsError(f"{folder} already exists. Choose it in Image setup or move it aside.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        archive = Path(tmp) / "comfy.zip"
        report(f"Downloading ComfyUI {REVISION[:8]} from GitHub…")
        url = f"https://codeload.github.com/Comfy-Org/ComfyUI/zip/{REVISION}"
        with urllib.request.urlopen(url, timeout=30) as response, archive.open("wb") as out:
            while data := response.read(256 * 1024):
                if stopped():
                    raise InterruptedError
                out.write(data)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise ValueError("The ComfyUI archive checksum does not match.")
        with zipfile.ZipFile(archive) as source:
            source.extractall(tmp)
        (Path(tmp) / f"ComfyUI-{REVISION}").rename(folder)

    def run(*args):
        with subprocess.Popen(args, cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace", **NO_WINDOW) as proc:
            while True:
                try:
                    output, _ = proc.communicate(timeout=.25)
                    break
                except subprocess.TimeoutExpired:
                    if stopped():
                        proc.kill()
                        raise InterruptedError
            if proc.returncode:
                raise RuntimeError(output.strip()[-1800:] or f"{args[0]} failed.")
            if stopped():
                raise InterruptedError
            return output.strip()

    try:
        report("Creating a private Python environment…")
        python = folder / ".venv" / PYTHON
        uv = shutil.which("uv")
        if uv:
            run(uv, "venv", "--python", "3.12", ".venv")
        else:
            run(sys.executable, "-m", "venv", ".venv")
            run(python, "-m", "pip", "install", "uv")
            uv = python.with_name("uv.exe" if os.name == "nt" else "uv")
        report("Installing PyTorch and ComfyUI dependencies. This may download several GB…")
        run(uv, "pip", "install", "--python", python, "--torch-backend", "auto",
            "-r", "requirements.txt", "opencv-python-headless")
        report("Checking PyTorch and image tools…")
        gpu = run(python, "-c", "import torch, torchvision, transformers, cv2, PIL; "
                  "print(torch.cuda.is_available() or torch.backends.mps.is_available())")
        if gpu == "False":
            (folder / ".polystudio-cpu").touch()
        (folder / "models").mkdir(exist_ok=True)
        return folder
    except Exception:
        shutil.rmtree(folder)
        raise


class SetupTask(QDialog):
    progress = pyqtSignal(str)

    def __init__(self, parent, title, task):
        super().__init__(parent, windowTitle=title)
        self.worker = Background()
        self.stop = threading.Event()
        self.result = None
        layout = QVBoxLayout(self)
        output = QPlainTextEdit(readOnly=True)
        self.progress.connect(output.appendPlainText)
        layout.addWidget(output)
        self.cancel = QPushButton("Cancel", clicked=self.reject)
        layout.addWidget(self.cancel, alignment=Qt.AlignmentFlag.AlignRight)
        self.resize(540, 230)
        self.worker.run(lambda: task(self.progress.emit, self.stop.is_set), self.finish)

    def reject(self):
        if isinstance(self.result, Exception):
            super().reject()
        else:
            self.stop.set()
            self.cancel.setEnabled(False)
            self.cancel.setText("Cancelling…")

    def finish(self, result):
        self.result = result
        if isinstance(result, InterruptedError):
            super().reject()
        elif isinstance(result, Exception):
            self.progress.emit(str(result))
            self.cancel.setText("Close")
            self.cancel.setEnabled(True)
        else:
            self.accept()
