"""PolyStudio's local image workspace."""
import json
import math
import secrets
import threading
import time
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import (
    QBuffer,
    QEvent,
    QIODevice,
    QPointF,
    QRectF,
    QSettings,
    QSize,
    QStandardPaths,
    Qt,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QDesktopServices,
    QImage,
    QImageReader,
    QIntValidator,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from image_catalog import Catalog
from image_engine import MODELS, Engine, Installation
from installer import Background
from look import icon

SIZES = {"Square": (1024, 1024), "Landscape": (1344, 768), "Portrait": (768, 1344),
         "Wide": (1280, 800), "Tall": (800, 1280)}


def image_size(image):
    ratio = image.width() / image.height()
    if not .25 <= ratio <= 4:
        raise ValueError("Choose an image between 1:4 and 4:1.")
    scale = math.sqrt(ratio)
    return round(32 * scale) * 32, round(32 / scale) * 32


def row(*widgets):
    layout = QHBoxLayout()
    for w in widgets:
        if w is None:
            layout.addStretch()
        else:
            layout.addWidget(w)
    return layout


def button(text, action, style="small"):
    b = QPushButton(text, objectName=style)
    b.clicked.connect(action)
    return b


class Picture(QPushButton):
    def __init__(self, image):
        super().__init__(objectName="picture", cursor=Qt.CursorShape.PointingHandCursor)
        self.image = image
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = self.image.rect()
        rect.setSize(rect.size().scaled(self.size() - QSize(4, 4), Qt.AspectRatioMode.KeepAspectRatio))
        rect.moveCenter(self.rect().center())
        p.drawImage(rect, self.image)


class Comparison(QWidget):
    """Keep the same crop across originals and results, even at different resolutions."""
    def __init__(self, source):
        super().__init__(mouseTracking=True)
        self.source = self.image = source
        self.mode = "Result"
        self.divider = .5
        self.zoom = 1.
        self.center = QPointF(.5, .5)
        self.drag = None
        self.before = False

    def eventFilter(self, obj, event):
        if (event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
                and event.key() == Qt.Key.Key_Space and not self.source.isNull()):
            if not event.isAutoRepeat():
                self.before = event.type() == QEvent.Type.KeyPress
                self.update()
            return True
        return super().eventFilter(obj, event)

    def frame(self):
        width = self.width() / 2 - 3 if self.mode == "Side by side" else self.width()
        scale = min(width / self.image.width(), self.height() / self.image.height())
        rect = QRectF(0, 0, self.image.width() * scale, self.image.height() * scale)
        rect.moveCenter(QPointF(width / 2, self.height() / 2))
        return rect

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#141617"))
        frame = self.frame()

        def draw(image):
            crop = QRectF(0, 0, image.width() / self.zoom, image.height() / self.zoom)
            crop.moveCenter(QPointF(image.width() * self.center.x(), image.height() * self.center.y()))
            painter.drawImage(frame, image, crop)

        if self.mode == "Side by side":
            draw(self.source)
            frame.moveRight(self.width() - frame.left())
        draw(self.source if self.before else self.image)
        if self.mode == "Slider" and not self.before:
            x = frame.left() + self.divider * frame.width()
            painter.setClipRect(QRectF(frame.left(), frame.top(), x - frame.left(), frame.height()))
            draw(self.source)
            painter.setClipping(False)
            painter.setPen(QPen(QColor("white"), 2))
            painter.drawLine(QPointF(x, frame.top()), QPointF(x, frame.bottom()))
            handle = QRectF(x - 16, frame.center().y() - 16, 32, 32)
            painter.setBrush(QColor("#1b1d1e"))
            painter.drawEllipse(handle)
            painter.drawText(handle, Qt.AlignmentFlag.AlignCenter, "↔")

    def move_center(self, point):
        edge = .5 / self.zoom
        self.center = QPointF(*(max(edge, min(1 - edge, v)) for v in (point.x(), point.y())))
        self.update()

    def magnify(self, factor, position=None):
        old = self.zoom
        self.zoom = max(1., min(12., old * factor))
        offset = QPointF()
        if position is not None:
            frame = self.frame()
            if self.mode == "Side by side" and position.x() >= self.width() / 2:
                frame.moveRight(self.width() - frame.left())
            delta = position - frame.center()
            offset = QPointF(delta.x() / frame.width(), delta.y() / frame.height())
        self.move_center(self.center + offset * (1 / old - 1 / self.zoom))

    def wheelEvent(self, event):
        self.magnify(1.25 ** (event.angleDelta().y() / 120), event.position())

    def mousePressEvent(self, event):
        frame = self.frame()
        divider = frame.left() + self.divider * frame.width()
        self.sliding = self.mode == "Slider" and (abs(event.position().x() - divider) <= 18 or self.zoom == 1)
        self.drag = event.position()
        self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event):
        frame = self.frame()
        x = (event.position().x() - frame.left()) / frame.width()
        if self.drag is None:
            slider = self.mode == "Slider" and (abs(x - self.divider) * frame.width() <= 18 or self.zoom == 1)
            self.setCursor(Qt.CursorShape.SplitHCursor if slider else Qt.CursorShape.OpenHandCursor
                           if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
        elif self.sliding:
            self.divider = min(1., max(0., x))
            self.update()
        else:
            delta = self.drag - event.position()
            self.drag = event.position()
            self.move_center(self.center + QPointF(delta.x() / frame.width(), delta.y() / frame.height()) / self.zoom)

    def mouseReleaseEvent(self, event):
        self.drag = None


class Prompt(QPlainTextEdit):
    attached = pyqtSignal(QImage)

    def insertFromMimeData(self, data):
        if data.hasImage():
            self.attached.emit(QImage(data.imageData()))
        elif data.hasUrls() and data.urls()[0].isLocalFile():
            self.attached.emit(read_image(data.urls()[0].toLocalFile()))
        else:
            super().insertFromMimeData(data)


def read_image(path):
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    return reader.read()


class Images(QSplitter):
    finished = pyqtSignal()

    def __init__(self, host):
        super().__init__(Qt.Orientation.Horizontal, childrenCollapsible=False)
        self.host = host
        self.engine = Engine()
        self.background = Background()
        self.cancelled = threading.Event()
        self.idle = QTimer(self, singleShot=True, interval=180_000, timeout=self.release)
        self.clock = QTimer(self, interval=500, timeout=self.tick)
        self.active = False
        self.stream = None
        self.source = QImage()
        self.current = None
        self.pictures = {}
        self.store = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)) / "PolyStudio"
        self.settings = QSettings("polystrata", "images")
        self.port = self.settings.value("port", 0, type=int)
        self.install = Installation(*(Path(self.settings.value(k, "")) for k in ("comfy", "python", "models")))

        self.toolbar = QWidget()
        self.state = QLabel(objectName="muted")
        self.unload = button("Release memory", self.release)
        self.unload.hide()
        self.setup = button("Image setup…", self.configure)
        self.folder = button("Open folder", self.open_folder)
        self.folder.setIcon(icon("folder"))
        tools = row(QLabel("Images", objectName="modelTitle"), self.state, None, self.unload, self.folder, self.setup)
        tools.setContentsMargins(0, 3, 0, 3)
        self.toolbar.setLayout(tools)

        self.sidebar = QWidget()
        self.history = QListWidget(objectName="imageHistory", accessibleName="Image history",
                                   horizontalScrollBarPolicy=Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
                                   textElideMode=Qt.TextElideMode.ElideRight)
        self.history.itemClicked.connect(self.restore)
        self.history.itemActivated.connect(self.restore)
        self.new = button("New image", self.reset)
        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(0, 10, 0, 0)
        side.addLayout(row(QLabel("Saved & recent", objectName="caption"), None, self.new))
        side.addWidget(self.history)

        self.controls = QWidget()
        form = QVBoxLayout(self.controls)
        form.setContentsMargins(20, 15, 20, 12)
        form.setSpacing(10)
        self.title = QLabel("Create an image", objectName="modelTitle")
        self.save = button("Save setup…", self.save_setup, "linkbtn")
        form.addLayout(row(self.title, None, self.save))
        self.prompt = Prompt(objectName="imagePrompt", accessibleName="Prompt", tabChangesFocus=True)
        self.prompt.setMinimumHeight(115)
        self.prompt.attached.connect(self.attach)
        form.addWidget(self.prompt, 1)
        self.thumb = QLabel()
        self.add = button("Add image…", self.choose)
        self.remove = button("Remove", lambda: self.attach(QImage(), clear=True), "linkbtn")
        self.hint = QLabel("or drop / paste", objectName="muted")
        form.addLayout(row(self.thumb, self.add, self.hint, None, self.remove))
        self.shape = QComboBox(accessibleName="Image size")
        self.shape.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for name, (w, h) in SIZES.items():
            self.shape.addItem(f"{w} × {h}", (w, h))
            self.shape.setItemData(self.shape.count() - 1, name, Qt.ItemDataRole.ToolTipRole)
        self.match = QLabel(objectName="muted")
        self.seed = QLineEdit(placeholderText="Random", accessibleName="Seed", clearButtonEnabled=True)
        self.seed.setValidator(QIntValidator(0, 2147483647, self.seed))
        self.seed.setMaximumWidth(115)
        self.seed.setToolTip("All selected models use the same seed. Clear for a new one each run.")
        sizes = row(self.shape, self.match, QLabel("Seed", objectName="caption"), self.seed)
        sizes.setStretch(0, 1)
        sizes.setStretch(1, 1)
        form.addLayout(sizes)
        form.addWidget(QFrame(objectName="rule"))
        self.all = button("Select all", self.select_all, "linkbtn")
        self.browse = button("Browse & download…", lambda: self.catalog())
        form.addLayout(row(QLabel("Models", objectName="blanktitle"), None, self.browse, self.all))
        self.models = {}
        for key, model in MODELS.items():
            check = QCheckBox(model.name)
            self.models[key] = check
            check.toggled.connect(self.update_action)
            form.addWidget(check)
        self.prompt.textChanged.connect(self.update_action)
        self.seed.textChanged.connect(self.update_action)
        scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        scroll.setWidget(self.controls)
        panel = QFrame(objectName="center")
        form_box = QVBoxLayout(panel)
        form_box.setContentsMargins(0, 0, 0, 14)
        form_box.addWidget(scroll)
        self.message = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText)
        self.message.setContentsMargins(20, 0, 20, 0)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form_box.addWidget(self.message)
        self.progress_bar = QProgressBar(textVisible=False)
        self.progress_bar.setFixedHeight(5)
        self.progress_bar.hide()
        form_box.addWidget(self.progress_bar)
        self.go = button("Generate", self.generate, "primary")
        self.go.setMinimumHeight(40)
        self.go.setToolTip("Ctrl+Enter")
        self.stop = button("Cancel", self.cancel)
        self.stop.hide()
        actions = row(self.go, self.stop)
        actions.setContentsMargins(20, 0, 20, 0)
        form_box.addLayout(actions)
        panel.setMinimumWidth(356)
        self.addWidget(panel)
        self.gallery = QWidget()
        self.grid = QGridLayout(self.gallery)
        self.grid.setContentsMargins(16, 16, 16, 16)
        self.grid.setSpacing(12)
        self.results = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame, objectName="imageResults")
        self.results.setWidget(self.gallery)
        output = QFrame(objectName="sidebar")
        out = QVBoxLayout(output)
        out.setContentsMargins(0, 0, 0, 0)
        out.addWidget(self.results, 1)
        self.guide = QLabel("Click a result to compare, copy or edit it.", objectName="muted",
                            alignment=Qt.AlignmentFlag.AlignCenter)
        self.guide.setContentsMargins(5, 0, 5, 15)
        out.addWidget(self.guide)
        self.addWidget(output)
        self.setStretchFactor(1, 1)
        self.setSizes([380, 780])
        self.setAcceptDrops(True)
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(keys, self, context=Qt.ShortcutContext.WidgetWithChildrenShortcut, activated=self.go.click)
        self.reset()

    def showEvent(self, event):
        super().showEvent(event)
        if not self.active:
            self.refresh_models()
            self.load_history()
            QTimer.singleShot(0, self.prompt.setFocus)

    def configure(self):
        dialog = QDialog(self, windowTitle="Local image setup")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Use an existing ComfyUI installation", objectName="blanktitle"))
        layout.addWidget(QLabel("Studio starts it offline when you generate. Model files stay where they are."))
        fields = {}
        for key, title in (("comfy", "ComfyUI folder"), ("python", "Python executable for ComfyUI"),
                           ("models", "Models folder")):
            field = QLineEdit(self.settings.value(key, ""), accessibleName=title)
            fields[key] = field

            def choose(_, name=key, label=title, edit=field):
                path = (QFileDialog.getOpenFileName(dialog, label)[0] if name == "python"
                        else QFileDialog.getExistingDirectory(dialog, label))
                if path:
                    edit.setText(path)
                    if name == "comfy":
                        fields["models"].setText(str(Path(path) / "models"))
                        for sub in (".venv/bin/python", "venv/bin/python", ".venv/Scripts/python.exe", "venv/Scripts/python.exe"):
                            if (Path(path) / sub).is_file():
                                fields["python"].setText(str(Path(path) / sub))
                                break
            layout.addWidget(QLabel(title, objectName="caption"))
            layout.addLayout(row(field, button("Choose…", choose)))
        shared = QCheckBox("Reuse this offline ComfyUI if running on 127.0.0.1")
        shared.setChecked(bool(self.port))
        port = QLineEdit(str(self.port or 8188), accessibleName="Local ComfyUI port")
        port.setValidator(QIntValidator(1, 65535, port))
        port.setMaximumWidth(85)
        layout.addLayout(row(shared, None, port))
        layout.addWidget(QLabel("Other clients of a shared engine can see its jobs, prompts and images.", objectName="muted"))
        details = QPlainTextEdit(readOnly=True, accessibleName="Required image files")

        def check():
            install = Installation(*(Path(f.text()).expanduser().absolute() if f.text() else Path() for f in fields.values()))
            problem = install.problem()
            lines = [problem] if problem else []
            for key, model in MODELS.items():
                missing = install.missing(key)
                lines.append(f"{model.name}  ·  {'Missing' if missing else 'Ready'}")
                lines.extend(missing or model.files())
            details.setPlainText("\n".join(lines))
            port.setEnabled(shared.isChecked())
            ok.setEnabled(not problem and (not shared.isChecked() or (port.text().isdecimal() and port.hasAcceptableInput())))
            return install

        layout.addWidget(QLabel("Save these paths, then use Browse & download in Images for missing files.", objectName="muted"))
        layout.addWidget(details)
        ok = button("Save", dialog.accept, "primary")
        layout.addLayout(row(None, button("Cancel", dialog.reject), ok))
        for field in fields.values():
            field.textChanged.connect(check)
        shared.toggled.connect(check)
        port.textChanged.connect(check)
        check()
        dialog.resize(640, 550)
        if dialog.exec():
            self.release()
            self.install = check()
            self.port = int(port.text()) if shared.isChecked() else 0
            self.settings.setValue("port", self.port)
            for name in fields:
                self.settings.setValue(name, str(getattr(self.install, name)))
            self.refresh_models()
            if not self.pictures:
                self.display()
        dialog.deleteLater()

    def catalog(self, key=None):
        dialog = Catalog(self, key or next(iter(self.selected()), "flux"))
        result = dialog.exec()
        dialog.deleteLater()
        if result == 2:
            self.configure()
            return
        self.refresh_models()
        if result and self.models[dialog.key].isEnabled():
            self.models[dialog.key].setChecked(True)
        if not self.pictures:
            self.display()

    def refresh_models(self):
        problem = self.install.problem()
        for key, box in self.models.items():
            model = MODELS[key]
            missing = self.install.missing(key)
            needs_image = key == "edit" and self.source.isNull()
            note = "Missing files" if missing else "Add image" if needs_image else "Licence" if key == "minimax" else ""
            box.setText(model.name + ("   ·   " + note if note else ""))
            box.setToolTip("\n".join(["Missing files:" if missing else f"{model.steps} steps  ·  CFG {model.cfg}",
                                      *(missing or model.files())]))
            box.setEnabled(not (problem or missing or needs_image))
            if not box.isEnabled():
                box.setChecked(False)
        if not self.selected():
            for key, box in self.models.items():
                if box.isEnabled() and key != "minimax":
                    box.setChecked(True)
                    break
        if not self.engine.process:
            self.state.setText("Setup needed" if problem else self.ready_text())
        self.update_action()

    def selected(self):
        return [key for key, box in self.models.items() if box.isChecked()]

    def select_all(self):
        select = self.all.text() == "Select all"
        for key, box in self.models.items():
            if box.isEnabled() and key != "minimax":
                box.setChecked(select)

    def update_action(self):
        if self.active:
            return
        n = len(self.selected())
        text = bool(self.prompt.toPlainText().strip())
        available = [box for key, box in self.models.items() if key != "minimax" and box.isEnabled()]
        self.all.setText("Clear" if available and all(box.isChecked() for box in available) else "Select all")
        self.all.setEnabled(bool(available))
        self.go.setText(f"Generate {n} images" if n > 1 else "Generate")
        valid = not self.seed.text() or (self.seed.text().isdecimal() and self.seed.hasAcceptableInput())
        self.go.setEnabled(bool(n and text and valid))
        self.save.setEnabled(text and valid)
        self.message.setToolTip("")
        self.message.setText("Use a seed from 0 to 2147483647." if not valid else
                             "One per model, same seed and size." if n > 1 else
                             "Choose Image setup to connect ComfyUI." if not n and self.install.problem() else
                             "Browse & download an image model." if not available and not n else
                             "Choose at least one model." if not n else "")
        self.message.setVisible(bool(self.message.text()))

    def reset(self):
        self.current = None
        self.setup_name = ""
        self.history.setCurrentRow(-1)
        self.prompt.clear()
        self.seed.clear()
        self.shape.setCurrentIndex(0)
        for box in self.models.values():
            box.setChecked(False)
        self.attach(QImage(), clear=True)
        self.prompt.setFocus()

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Add an image", "", "Images (*.jpg *.jpeg *.png *.webp *.bmp);;All files (*)")
        if path:
            self.attach(read_image(path))

    def dragEnterEvent(self, event):
        data = event.mimeData()
        if not self.active and (data.hasImage() or (data.hasUrls() and data.urls()[0].isLocalFile())):
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.prompt.insertFromMimeData(event.mimeData())
        event.acceptProposedAction()

    def attach(self, image, clear=False):
        if self.active:
            return
        if not clear:
            try:
                if image.isNull():
                    raise ValueError("Couldn’t read this image. Try a PNG or JPEG.")
                w, h = image_size(image)
            except ValueError as error:
                QMessageBox.warning(self, "Add image", str(error))
                return
            self.match.setText(f"Match  ·  {w} × {h}")
            self.thumb.setPixmap(QPixmap.fromImage(image.scaled(78, 52, Qt.AspectRatioMode.KeepAspectRatio,
                                                               Qt.TransformationMode.SmoothTransformation)))
        self.current = None
        self.setup_name = ""
        self.source = image
        self.add.setText("Add image…" if clear else "Replace…")
        self.title.setText("Create an image" if clear else "Edit an image")
        self.prompt.setPlaceholderText("Describe the image you want…" if clear else "What should change? What should stay the same?")
        for widget in (self.thumb, self.remove, self.match):
            widget.setVisible(not clear)
        self.shape.setVisible(clear)
        self.hint.setVisible(clear)
        self.refresh_models()
        self.display()

    def open_folder(self):
        path = self.current or self.store
        try:
            path.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        except OSError as error:
            QMessageBox.warning(self, "Open folder", str(error))

    def load_history(self):
        self.history.clear()
        saved = 0
        for path in sorted(self.store.glob("*/run.json"), reverse=True):
            try:
                info = json.loads(path.read_text(encoding="utf-8"))
                name = info.get("name") or info.get("setup") or " ".join(info["prompt"].split())
                label = "Saved setup" if info.get("name") else info["date"]
                if info.get("results"):
                    keys = list(info["results"])
                    label += "  ·  " + (f"{len(keys)} images" if len(keys) > 1 else MODELS[keys[0]].name)
                item = QListWidgetItem(name[:75] + "\n" + label)
                item.setData(Qt.ItemDataRole.UserRole, path)
                item.setToolTip(name[:500])
                if info.get("name"):
                    self.history.insertItem(saved, item)
                    saved += 1
                else:
                    self.history.addItem(item)
                if self.current == path.parent:
                    self.history.setCurrentItem(item)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                continue

    def restore(self, item):
        path = item.data(Qt.ItemDataRole.UserRole)
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
            source = read_image(path.parent / "input.png") if info["edit"] else QImage()
            if info["edit"] and source.isNull():
                raise ValueError("The original image is missing.")
            self.attach(source, clear=not info["edit"])
            self.prompt.setPlainText(info["prompt"])
            self.seed.setText(str(info["seed"]))
            self.shape.setCurrentIndex(info["shape"] if info["shape"] in range(self.shape.count()) else 0)
            for key, box in self.models.items():
                box.setChecked(box.isEnabled() and key in info["models"] and key != "minimax")
            self.current = path.parent
            self.setup_name = info.get("name") or info.get("setup", "")
            self.display(info.get("results", {}))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            QMessageBox.warning(self, "Reopen images", str(error))

    def save_setup(self):
        name, ok = QInputDialog.getText(self, "Save image setup", "Name")
        if ok and name.strip() and self.snapshot(name.strip()):
            self.setup_name = name.strip()

    def snapshot(self, name=""):
        now = datetime.now()
        folder = self.store / now.strftime("%Y%m%d-%H%M%S-%f")
        seed = self.seed.text() or ("" if name else secrets.randbelow(2**31))
        info = {"name": name, "setup": self.setup_name, "date": now.strftime("%d %b  %H:%M"),
                "prompt": self.prompt.toPlainText(), "models": self.selected(),
                    "shape": self.shape.currentIndex(), "seed": seed, "edit": not self.source.isNull(), "results": {}}
        try:
            folder.mkdir(parents=True)
            if info["edit"] and not self.source.save(str(folder / "input.png")):
                raise OSError("Couldn’t save the reference image.")
            (folder / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        except OSError as error:
            QMessageBox.warning(self, "Save images", str(error))
            return None
        self.load_history()
        return folder, info

    def display(self, results=None):
        while self.grid.count():
            self.grid.takeAt(0).widget().deleteLater()
        self.pictures = {}
        self.guide.setVisible(bool(results))
        if results:
            self.guide.setText("Click a result to compare, copy or edit it.")
            keys = [k for k in results if k in MODELS]
            for i, key in enumerate(keys):
                view = QWidget()
                col = QVBoxLayout(view)
                col.setContentsMargins(0, 0, 0, 0)
                seconds = results[key]
                col.addLayout(row(QLabel(MODELS[key].name, objectName="runtimeHeading", toolTip=self.models[key].toolTip()), None,
                                  QLabel(f"{seconds:.1f} s", objectName="muted")))
                image = read_image(self.current / f"{key}.png")
                if image.isNull():
                    col.addWidget(QLabel("Image missing", objectName="muted"))
                else:
                    self.pictures[key] = image
                    pic = Picture(image)
                    pic.setMinimumHeight(150)
                    pic.setAccessibleName("View " + MODELS[key].name)
                    pic.clicked.connect(lambda _, k=key: self.inspect(k))
                    col.addWidget(pic, 1)
                self.grid.addWidget(view, i // 2, i % 2)
        elif not self.source.isNull():
            pic = Picture(self.source)
            pic.setAccessibleName("View original")
            pic.clicked.connect(lambda: self.inspect(None))
            self.grid.addWidget(pic, 0, 0)
            self.guide.setText("Original")
            self.guide.show()
        else:
            empty = QWidget()
            col = QVBoxLayout(empty)
            col.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if self.active:
                col.addWidget(QLabel("Generating…", objectName="blanktitle"))
            elif self.install.problem():
                col.addWidget(QLabel("Set up local generation", objectName="blanktitle"))
                col.addWidget(QLabel("Choose ComfyUI and your model folder.", objectName="muted"))
                col.addWidget(button("Image setup…", self.configure, "primary"))
            elif not any(box.isEnabled() for key, box in self.models.items() if key != "minimax"):
                col.addWidget(QLabel("Choose an image model", objectName="blanktitle"))
                col.addWidget(button("Browse & download…", lambda: self.catalog(), "primary"))
            else:
                col.addWidget(QLabel("Drop an image here to edit", objectName="blanktitle"))
                col.addWidget(QLabel("Or type a prompt to start from scratch.", objectName="muted"))
                col.addWidget(button("Choose image…", self.choose))
            self.grid.addWidget(empty, 0, 0)

    def inspect(self, key):
        dialog = QDialog(self, windowTitle="View image")
        layout = QVBoxLayout(dialog)
        keys = list(self.pictures) or [None]
        canvas = Comparison(self.source)
        title = QLabel(objectName="blanktitle")
        original_title = QLabel("Original", objectName="blanktitle")
        meta = QLabel(objectName="muted")
        hint = QLabel("Hold Space for original", objectName="muted")
        layout.addLayout(row(original_title, None, hint, None, title, meta))
        layout.addWidget(canvas, 1)
        compare = bool(key and not self.source.isNull())
        hint.setVisible(compare)
        original_title.setVisible(compare)
        mode = QComboBox(accessibleName="Compare with original")
        mode.addItems(["Side by side", "Slider", "Result"])
        mode.setVisible(compare)

        def change_mode(value):
            canvas.mode = value
            original_title.setVisible(value != "Result")
            canvas.update()

        def show(index):
            nonlocal key
            key = keys[index % len(keys)]
            title.setText(MODELS[key].name if key else "Original")
            canvas.image = self.pictures.get(key, self.source)
            canvas.update()
            meta.setText(f"{canvas.image.width()} × {canvas.image.height()}")

        if compare:
            mode.currentTextChanged.connect(change_mode)
            change_mode(mode.currentText())
        show(keys.index(key))
        actions = row(mode, button("−", lambda: canvas.magnify(.8)), button("Fit", lambda: canvas.magnify(0)),
                      button("+", lambda: canvas.magnify(1.25)), None)
        if len(keys) > 1:
            for label, delta in (("Left", -1), ("Right", 1)):
                b = button("", lambda _, d=delta: show(keys.index(key) + d))
                b.setIcon(icon(label.lower()))
                QShortcut(label, dialog, activated=b.click)
                b.setAccessibleName(label)
                actions.addWidget(b)
        actions.addWidget(button("Copy", lambda: QApplication.clipboard().setImage(canvas.image)))

        def save_as():
            path, _ = QFileDialog.getSaveFileName(dialog, "Save image", f"{title.text()}.png", "PNG (*.png)")
            if path and not canvas.image.save(path, "PNG"):
                QMessageBox.warning(dialog, "Save image", "Couldn’t write the image.")
        actions.addWidget(button("Save as…", save_as))
        if key and not self.active:
            actions.addWidget(button("Edit this image", lambda: dialog.done(2), "primary"))
        actions.addWidget(button("Close", dialog.reject))
        layout.addLayout(actions)
        if compare:
            for widget in [dialog, *dialog.findChildren(QWidget)]:
                widget.installEventFilter(canvas)
        dialog.resize(self.window().size() - QSize(60, 80))
        if dialog.exec() == 2:
            self.attach(canvas.image)
            self.prompt.clear()
            self.prompt.setFocus()
        dialog.deleteLater()

    def generate(self):
        if self.active or not self.go.isEnabled():
            return
        srv = self.host.srv
        if self.host.busy() or (srv.get("source") and (srv.get("health") or {}).get("loaded") is not False):
            QMessageBox.information(self, "Images", "Finish the current task and stop the chat model in My models first.")
            return
        if self.install.problem() or any(self.install.missing(k) for k in self.selected()):
            self.refresh_models()
            self.configure()
            return
        if "minimax" in self.selected() and QMessageBox.question(
                self, "MiniMax H3 Image", "MiniMax restricts where you may use these weights. Check the model licence "
                "for the location of this computer. Are you authorised to run it here?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No
        ) != QMessageBox.StandardButton.Yes:
            return
        saved = self.snapshot()
        if not saved:
            return
        self.current, self.info = saved
        self.state.setText("Starting local engine…")
        self.queue = list(self.info["models"])
        self.errors = []
        self.idle.stop()
        self.cancelled.clear()
        self.set_active(True)
        self.display()
        self.progress_bar.setRange(0, 0)
        self.stage = "Connecting to ComfyUI" if self.port else "Starting ComfyUI"
        self.started = time.monotonic()
        self.tick()
        self.clock.start()
        self.reference = None
        self.background.run(lambda: self.engine.start(self.install, self.cancelled, self.port), self.next_model)

    def set_active(self, active):
        self.active = active
        for w in (self.sidebar, self.controls, self.setup):
            w.setEnabled(not active)
        self.stop.setVisible(active)
        self.progress_bar.setVisible(active)
        self.stop.setEnabled(active)
        self.go.setVisible(not active)
        self.unload.setVisible(not active and self.engine.process is not None)
        self.host.update_buttons()

    def tick(self):
        elapsed = int(time.monotonic() - self.started)
        self.message.setText(f"{self.stage}  ·  {elapsed} s")
        self.message.show()

    def progress(self, message):
        event = json.loads(message)
        if not self.active or self.cancelled.is_set():
            return
        data = event["data"]
        if event["type"] == "progress":
            self.stage = f"Rendering  ·  {data['value'] * 100 // max(data['max'], 1)}%"
            step, total = data["value"], data["max"]
            if step == 1:
                self.first_step = time.monotonic()
            elif self.first_step and 1 < step < total:
                remaining = (time.monotonic() - self.first_step) * (total - step) / (step - 1)
                self.stage += f"  ·  ~{max(1, round(remaining))} s left"
            self.progress_bar.setRange(0, data["max"])
            self.progress_bar.setValue(data["value"])
        elif event["type"] == "executing":
            phase = {"model": "Loading model", "clip": "Loading prompt encoder", "text": "Reading prompt",
                     "source": "Reading image", "condition": "Reading image", "sample": "Starting render",
                     "decode": "Decoding image", "save": "Saving image"}
            self.stage = phase.get(data.get("node"), self.stage)
        self.tick()

    def next_model(self, error=None):
        if error or self.cancelled.is_set() or not self.queue:
            self.finish(error)
            return
        if self.stream is None:
            try:
                from PyQt6.QtWebSockets import QWebSocket
            except ImportError:
                pass
            else:
                self.stream = QWebSocket()
                self.stream.textMessageReceived.connect(self.progress)
                self.stream.open(QUrl(f"ws://127.0.0.1:{self.engine.port}/ws?clientId={self.engine.client}"))
        key = self.queue.pop(0)
        count = len(self.info["models"])
        suffix = "  ·  Shared engine" if self.engine.shared else ""
        self.state.setText(f"{count - len(self.queue)}/{count}  ·  {MODELS[key].name}{suffix}")
        self.stage = "Waiting for engine" if self.engine.shared else "Preparing"
        self.first_step = None
        self.progress_bar.setRange(0, 0)
        self.started = time.monotonic()
        self.tick()
        w, h = self.shape.currentData()
        if self.info["edit"]:
            w, h = image_size(self.source)

        def render():
            if self.info["edit"] and self.reference is None:
                buffer = QBuffer()
                buffer.open(QIODevice.OpenModeFlag.WriteOnly)
                scaled = self.source.scaled(w, h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
                if not scaled.save(buffer, "PNG"):
                    raise OSError("Couldn’t prepare the input image.")
                self.reference = self.engine.upload(bytes(buffer.data()))
            return self.engine.render(key, self.info["prompt"], w, h, int(self.info["seed"]), self.reference, self.cancelled)

        def done(result):
            if isinstance(result, RuntimeError) and (self.engine.shared or self.engine.process.poll() is None):
                self.errors.append(f"{MODELS[key].name}: {result}")
            elif isinstance(result, Exception):
                self.finish(result)
                return
            else:
                png, seconds = result
                try:
                    if QImage.fromData(png).isNull():
                        raise OSError("ComfyUI returned an unreadable image.")
                    (self.current / f"{key}.png").write_bytes(png)
                    self.info["results"][key] = seconds
                    tmp = self.current / "run.tmp"
                    tmp.write_text(json.dumps(self.info, indent=2), encoding="utf-8")
                    tmp.replace(self.current / "run.json")
                except OSError as save_error:
                    self.finish(save_error)
                    return
                self.display(self.info["results"])
            self.next_model()

        self.background.run(render, done)

    def finish(self, error):
        self.clock.stop()
        stopped = self.cancelled.is_set()
        if self.engine.shared or stopped or error or self.errors:
            self.release()
        else:
            self.idle.start()
            self.state.setText("Local  ·  Ready")
        self.set_active(False)
        if not self.info["results"]:
            self.display()
        self.update_action()
        count = len(self.info["results"])
        message = f"Saved {count}  ·  Seed {self.info['seed']}" if count else ""
        if stopped and (not error or isinstance(error, InterruptedError)):
            message = f"Cancelled. {count} saved."
        elif error or self.errors:
            if error:
                self.errors.append(str(error))
            message = "\n".join(self.errors)
            self.message.setToolTip(message)
            if len(message) > 200:
                message = message[:200] + "…"
        self.message.setText(message)
        self.message.show()
        self.load_history()
        self.finished.emit()

    def cancel(self):
        self.stop.setEnabled(False)
        self.cancelled.set()
        self.stage = "Cancelling"
        self.tick()

    def ready_text(self):
        return "Local  ·  Sharing enabled" if self.port else "Local  ·  Starts on demand"

    def release(self):
        self.idle.stop()
        if self.stream is not None:
            self.stream.abort()
            self.stream.deleteLater()
            self.stream = None
        self.engine.stop()
        self.unload.hide()
        self.state.setText(self.ready_text())
