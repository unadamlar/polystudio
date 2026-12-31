"""Browse supported image recipes offline and fetch only their missing files."""
import shutil
import threading
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from image_engine import EXTRAS, FILES, FLUX, MODELS, SLIM, UNION
from image_tools import fit_dialog
from installer import HF, Background, download

NOTES = {
    "flux": "Create or edit. Shares its prompt encoder and decoder with both Fibo models.",
    "fibo": "Create or edit with plain text or a structured JSON prompt. Uses stronger prompt guidance by default.",
    "edit": "Edit an existing image in four steps by default. Add a reference to use it.",
    "ming": "Create or edit designs. Uses the smaller Ling W4A8 prompt encoder.",
    "turbo": "Create or edit on a fixed eight-step schedule. Shares two files with regular Qwen.",
    "qwen": "Create or edit with adjustable steps. Shares two files with Qwen Turbo.",
    "minimax": "Manual installation only. Check the licence for the location of this computer before use.",
    "edges": "Guide Qwen Image 2.1 using outlines detected in the source. Requires regular Qwen Image 2.1 separately.",
    "segment": "Select an object with a click in Paint mask. Runs locally on CPU using ComfyUI’s Python and Transformers.",
    "assistant": "Suggest an editing prompt from an image. Reuses the Qwen3-VL 4B encoder from FLUX and Fibo.",
}
TITLES = {**{k: m.name for k, m in MODELS.items()}, **{k: v[0] for k, v in EXTRAS.items()}}


def gb(size):
    if size < 1e6:
        return f"{size / 1e3:.0f} KB"
    if size < 1e8:
        return f"{size / 1e6:.1f} MB"
    return f"{size / 1e9:.2f} GB"


def remaining(folder, name):
    size = FILES[Path(name).stem][1]
    part = folder / (name + ".part")
    return max(0, size - (part.stat().st_size if part.is_file() else 0))


def fetch(folder, names, report, stopped):
    for index, name in enumerate(names, 1):
        if stopped():
            raise InterruptedError
        dest = folder / name
        if dest.exists():
            raise FileExistsError(f"Move {dest} aside before trying again.")
        source, size, sha = FILES[dest.stem]
        repo, revision = source
        path = dest.name if source in (FLUX, SLIM, UNION) else name
        label = f"{index}/{len(names)}  ·  {dest.name}"

        def update(event, label=label, size=size):
            if event["event"] == "progress":
                done = event["done_bytes"]
                report(f"{label}\n{gb(done)} of {gb(size)}", done * 100 // size)
            else:
                report(event["message"], 100)

        report(label, 0)
        download(repo, [(path, size, sha)], dest.parent, update, stopped, revision)


class Catalog(QDialog):
    progress = pyqtSignal(str, int)

    def __init__(self, page, key):
        super().__init__(page, windowTitle="Browse image models")
        self.page = page
        self.install = page.install
        self.worker = Background()
        self.stop = threading.Event()
        self.progress.connect(self.show_progress)
        layout = QHBoxLayout(self)
        fit_dialog(self, 790, 480)
        self.list = QListWidget(objectName="imageHistory", accessibleName="Supported image models")
        self.list.setMinimumWidth(222)
        layout.addWidget(self.list)
        detail = QVBoxLayout()
        layout.addLayout(detail, 1)
        self.title = QLabel(objectName="modelTitle")
        self.note = QLabel(wordWrap=True)
        self.files = QLabel(textFormat=Qt.TextFormat.PlainText, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        self.location = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText)
        self.link = QPushButton("View on Hugging Face ↗", objectName="linkbtn")
        self.link.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.url)))
        for w in (self.title, self.note, self.files, self.location, self.link):
            detail.addWidget(w)
        detail.addStretch()
        self.status = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.bar = QProgressBar()
        self.bar.hide()
        detail.addWidget(self.status)
        detail.addWidget(self.bar)
        actions = QHBoxLayout()
        detail.addLayout(actions)
        actions.addStretch()
        self.close_button = QPushButton("Close", clicked=self.reject)
        self.action = QPushButton(objectName="primary", clicked=self.apply)
        actions.addWidget(self.close_button)
        actions.addWidget(self.action)
        self.close_button.setDefault(True)
        self.list.addItems(list(TITLES.values()))
        self.list.currentRowChanged.connect(self.refresh)
        self.list.setCurrentRow(list(TITLES).index(key))

    def refresh(self):
        for i, (key, title) in enumerate(TITLES.items()):
            missing = self.install.missing(key)
            state = "Installed" if not missing else "Manual" if key == "minimax" else gb(
                sum(remaining(self.install.models, n) for n in missing)) + " to download"
            self.list.item(i).setText(title + "\n" + state)
        self.key = key = list(TITLES)[self.list.currentRow()]
        self.title.setText(TITLES[key])
        if key in EXTRAS:
            names = EXTRAS[key][1]
            roles = ("Settings", "Preprocessing", "Weights") if key == "segment" else ("Weights",)
            self.note.setText(NOTES[key])
        else:
            model = MODELS[key]
            names, roles = model.files(), ("Model", "Prompt encoder", "Decoder")
            self.note.setText(f"{NOTES[key]}\n\n{model.steps} steps  ·  Guidance {model.cfg}  ·  "
                              + ("W4A8" if key == "minimax" else "INT8 ConvRot"))
        self.url = ("https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE" if key == "minimax"
                    else f"{HF}/{FILES[Path(names[0]).stem][0][0]}")
        self.missing = self.install.missing(key)
        lines = []
        total = needed = 0
        conflict = ""
        for role, name in zip(roles, names):
            path = self.install.models / name
            state = "Installed" if name not in self.missing else "Missing"
            spec = FILES.get(path.stem)
            if spec:
                source, size, _ = spec
                if name in self.missing:
                    total += size
                    needed += remaining(self.install.models, name)
                    if path.exists():
                        conflict = f"{path.name} has an unexpected size. Move it aside to download the listed version."
                state += f"  ·  {gb(size)}  ·  {source[0].split('/')[0]}"
            lines.append(f"{role}  ·  {state}\n{path.name}")
        self.files.setText("\n\n".join(lines))
        problem = self.install.problem()
        self.location.setText("Choose a folder in Image setup." if problem else f"Folder: {self.install.models}")
        self.status.clear()
        self.action.setEnabled(True)
        if problem:
            self.action.setText("Image setup…")
        elif key == "minimax":
            self.action.setText("Select manually in Images")
            self.action.setEnabled(False)
        elif self.missing:
            free = shutil.disk_usage(self.install.models).free
            label = "Resume" if needed < total else "Download"
            self.action.setText(f"{label} {gb(needed)}" if needed else "Verify files")
            self.status.setText(conflict or f"{gb(free)} free. Only missing files come from {HF}. Partial files resume.")
            if free < needed:
                conflict = f"Free another {gb(needed - free)} to continue."
                self.status.setText(conflict)
            self.action.setEnabled(not conflict)
        else:
            self.action.setText("Done" if key in EXTRAS else "Select model")
            self.action.setEnabled(key != "edit" or not self.page.source.isNull())

    def apply(self):
        if self.install.problem():
            self.done(2)
        elif not self.missing:
            self.accept()
        else:
            self.stop.clear()
            self.list.setEnabled(False)
            self.action.setEnabled(False)
            self.close_button.setText("Cancel download")
            self.bar.show()
            self.worker.run(lambda: fetch(self.install.models, self.missing, self.progress.emit, self.stop.is_set),
                            self.finished_download)

    def show_progress(self, text, percent):
        self.status.setText(text)
        self.bar.setValue(percent)

    def reject(self):
        if self.list.isEnabled():
            super().reject()
        else:
            self.stop.set()
            self.close_button.setText("Cancelling…")
            self.close_button.setEnabled(False)

    def finished_download(self, error):
        self.list.setEnabled(True)
        self.close_button.setEnabled(True)
        self.close_button.setText("Close")
        self.bar.hide()
        self.refresh()
        if isinstance(error, InterruptedError):
            self.status.setText("Cancelled. Download again to resume.")
        elif error:
            self.status.setText(f"Download failed: {error}")
        else:
            self.status.setText("Download complete. Checksums match.")
