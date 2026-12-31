"""Browse supported image recipes offline and fetch only their missing files."""
import hashlib
import shutil
import threading
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from image_engine import EXTRAS, FILES, FLUX, MODELS, SLIM, UNION, recipe
from image_tools import fit_dialog
from installer import HF, Background, download
from look import GREEN, GREY

NOTES = {
    "flux": "Create or edit. Shares its prompt encoder and decoder with both Fibo models.",
    "fibo": "Create or edit with plain text or a structured JSON prompt. Uses stronger prompt guidance by default.",
    "edit": "Edit an existing image in four steps by default. Add a reference to use it.",
    "ming": "Create or edit designs. Uses the smaller Ling W4A8 prompt encoder.",
    "ming01": "Earlier Ming Design release. Uses its own Ling 0.1 W4A8 encoder and shares the decoder with 0.2.",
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


def verify(folder, names, report, stopped):
    for name in names:
        path = folder / name
        _, size, sha = FILES[path.stem]
        digest = hashlib.sha256()
        with path.open("rb") as source:
            percent = -1
            while chunk := source.read(1 << 24):
                if stopped():
                    raise InterruptedError
                digest.update(chunk)
                done = source.tell() * 100 // size
                if done != percent:
                    report(f"Checking {path.name}…", done)
                    percent = done
        if digest.hexdigest() != sha:
            raise ValueError(f"{path.name} does not match the listed release. No files were changed.")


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
        layout.setSpacing(16)
        fit_dialog(self, 880, 600)
        browser = QVBoxLayout()
        browser.setSpacing(6)
        layout.addLayout(browser, 9)
        self.search = QLineEdit(placeholderText="Find model, quant or publisher", clearButtonEnabled=True)
        self.search.textChanged.connect(self.filter_models)
        browser.addWidget(self.search)
        self.list = QTreeWidget(rootIsDecorated=False, accessibleName="Supported image models")
        self.list.setHeaderLabels(["Model or tool", "Format", "Download"])
        header = self.list.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        end = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        self.list.headerItem().setTextAlignment(2, end)
        browser.addWidget(self.list)
        right = QVBoxLayout()
        right.setSpacing(6)
        layout.addLayout(right, 11)
        self.empty = QLabel("No matching models or tools.", objectName="muted")
        self.empty.hide()
        right.addWidget(self.empty, 1)
        self.details = QWidget()
        right.addWidget(self.details, 1)
        detail = QVBoxLayout(self.details)
        detail.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel(objectName="modelTitle")
        self.note = QLabel(wordWrap=True)
        self.files = QLabel(textFormat=Qt.TextFormat.PlainText, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        self.location = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText)
        self.link = QPushButton("View on Hugging Face ↗", objectName="linkbtn")
        self.link.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.url)))
        for w in (self.title, self.note, self.files, self.location):
            detail.addWidget(w)
        detail.addWidget(self.link, alignment=Qt.AlignmentFlag.AlignLeft)
        detail.addStretch()
        self.status = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.bar = QProgressBar()
        self.bar.hide()
        detail.addWidget(self.status)
        detail.addWidget(self.bar)
        actions = QHBoxLayout()
        right.addLayout(actions)
        self.check = QPushButton("Verify files", clicked=lambda: self.start(verify, self.names))
        actions.addWidget(self.check)
        actions.addStretch()
        self.close_button = QPushButton("Close", clicked=self.reject)
        self.action = QPushButton(objectName="primary", clicked=self.apply)
        actions.addWidget(self.close_button)
        actions.addWidget(self.action)
        self.close_button.setDefault(True)
        self.rows = {}
        order = {name: i for i, name in enumerate(TITLES)}
        for name in sorted(TITLES, key=lambda k: order[recipe(k)]):
            title = TITLES[recipe(name)]
            model = MODELS.get(name)
            item = QTreeWidgetItem(self.list, [title, model.precision() if model else ""])
            item.setData(0, Qt.ItemDataRole.UserRole, name)
            item.setToolTip(0, f"{title}\n{model.release()}" if model else title)
            item.setForeground(1, QColor(GREY))
            item.setTextAlignment(2, end)
            self.rows[name] = item
        self.list.setCurrentItem(self.rows[key])
        self.refresh()
        self.list.currentItemChanged.connect(self.show_details)

    def filter_models(self):
        words = self.search.text().lower().split()
        first = None
        for item in self.rows.values():
            text = (item.toolTip(0) + " " + item.toolTip(2)).lower()
            match = all(word in text for word in words)
            item.setHidden(not match)
            if match and first is None:
                first = item
        self.empty.setVisible(first is None)
        self.details.setVisible(first is not None)
        self.action.setVisible(first is not None)
        self.check.setVisible(first is not None and not self.missing)
        if first is not None and self.list.currentItem().isHidden():
            self.list.setCurrentItem(first)

    def refresh(self):
        for key, item in self.rows.items():
            missing = self.install.missing(key)
            state = "Installed" if not missing else "Manual" if key == "minimax" else gb(
                sum(remaining(self.install.models, n) for n in missing))
            item.setText(2, state)
            item.setToolTip(2, state + " to download" if missing and key != "minimax" else state)
            item.setForeground(2, QColor(GREY if missing else GREEN))
        self.show_details()

    def show_details(self):
        self.key = key = self.list.currentItem().data(0, Qt.ItemDataRole.UserRole)
        self.title.setText(TITLES[recipe(key)])
        if key in EXTRAS:
            names = EXTRAS[key][1]
            roles = ("Settings", "Preprocessing", "Weights") if key == "segment" else ("Weights",)
            self.note.setText(NOTES[key])
        else:
            model = MODELS[key]
            names, roles = model.files(), ("Model", "Prompt encoder", "Decoder")
            repo, rev = FILES[model.weights][0]
            self.note.setText(f"{model.release()}  ·  {model.steps} steps  ·  Guidance {model.cfg}\n"
                              f"{repo}  ·  {rev[:8]}\n\n{NOTES[recipe(key)]}")
        repo, rev = FILES[Path(names[0]).stem][0]
        self.link.setText("View MiniMax licence ↗" if key == "minimax" else "View release on Hugging Face ↗")
        self.url = ("https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE" if key == "minimax"
                    else f"{HF}/{repo}/tree/{rev}")
        self.missing = self.install.missing(key)
        self.names = names
        self.check.setVisible(not self.missing)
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
            self.action.setText("Manual install only" if self.missing else "Select manually in Images")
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
            self.action.setEnabled(recipe(key) != "edit" or not self.page.source.isNull())
            self.status.setText("Files found by name and size. Verify files to check the release checksums."
                                if self.action.isEnabled() else "Add an input image in Images to select this model.")

    def apply(self):
        if self.install.problem():
            self.done(2)
        elif not self.missing:
            self.accept()
        else:
            self.start(fetch, self.missing)

    def start(self, task, names):
        self.stop.clear()
        self.list.setEnabled(False)
        self.search.setEnabled(False)
        self.check.setEnabled(False)
        self.action.setEnabled(False)
        self.close_button.setText("Cancel download" if task == fetch else "Cancel check")
        self.bar.show()
        self.worker.run(lambda: task(self.install.models, names, self.progress.emit, self.stop.is_set),
                        lambda error: self.finished_download(error, task == verify))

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

    def finished_download(self, error, checking=False):
        self.list.setEnabled(True)
        self.search.setEnabled(True)
        self.check.setEnabled(True)
        self.close_button.setEnabled(True)
        self.close_button.setText("Close")
        self.bar.hide()
        self.refresh()
        if isinstance(error, InterruptedError):
            self.status.setText("Check cancelled." if checking else "Cancelled. Download again to resume.")
        elif error:
            self.status.setText(f"Check failed: {error}" if checking else f"Download failed: {error}")
        else:
            self.status.setText("All files match the listed checksums." if checking else
                                "Download complete. Downloaded files match their checksums.")
