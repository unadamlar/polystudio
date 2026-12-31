"""Image model details, verification and resumable downloads."""
import hashlib
import shutil
from pathlib import Path

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from image_engine import EXTRAS, FILES, FLUX, MODELS, SLIM, UNION, recipe
from image_tools import fit_dialog
from installer import HF, download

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
    "assistant": "Write a detailed image prompt from your description or an image. Local uncensored Qwen3-VL 4B.",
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


class ModelDetails(QDialog):
    def __init__(self, page, key):
        super().__init__(page, windowTitle="Image model details")
        self.install = page.install
        detail = QVBoxLayout(self)
        fit_dialog(self, 525, 530)
        detail.addWidget(QLabel(TITLES[recipe(key)], objectName="modelTitle"))
        self.note = QLabel(wordWrap=True)
        self.files = QLabel(textFormat=Qt.TextFormat.PlainText, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        self.location = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText)
        self.link = QPushButton("View on Hugging Face ↗", objectName="linkbtn")
        self.link.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.url)))
        for w in (self.note, self.files, self.location):
            detail.addWidget(w)
        detail.addWidget(self.link, alignment=Qt.AlignmentFlag.AlignLeft)
        detail.addStretch()
        self.status = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        detail.addWidget(self.status)
        actions = QHBoxLayout()
        detail.addLayout(actions)
        actions.addStretch()
        actions.addWidget(QPushButton("Close", clicked=self.reject, default=True))
        self.action = QPushButton(objectName="primary", clicked=self.accept)
        actions.addWidget(self.action)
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
        if problem:
            self.action.setText("Image setup…")
        elif key == "minimax" and self.missing:
            self.action.setText("Manual install only")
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
            self.action.setText("Verify files")
            self.status.setText("Files found by name and size. Verify files to check the release checksums.")
        if page.file_conflict(key, self.missing or self.names):
            self.action.setEnabled(False)
            self.status.setText("Work on these files is already in progress.")
