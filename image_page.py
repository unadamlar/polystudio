"""PolyStudio's local image workspace."""
import json
import math
import re
import secrets
import shutil
import threading
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path

from PyQt6.QtCore import (
    QEvent,
    QFile,
    QIODevice,
    QPointF,
    QRectF,
    QSaveFile,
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
    QIcon,
    QImage,
    QImageIOHandler,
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
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from image_catalog import TITLES, ModelDetails, fetch, gb, remaining, verify
from image_engine import (
    EXTRAS,
    FORCEEDIT,
    MODELS,
    UPSCALER,
    Engine,
    Installation,
    recipe,
)
from image_setup import (
    SetupTask,
    find_comfy,
    install_comfy,
    managed_folder,
    python_for,
    search_roots,
)
from image_tools import MaskDialog, blank, composite, extend, fit_dialog, png
from installer import Background
from look import icon

SIZES = {"Square": (1024, 1024), "Landscape": (1344, 768), "Portrait": (768, 1344),
         "Wide": (1280, 800), "Tall": (800, 1280), "16:9": (1280, 720)}
PRESETS = {
    "Faithful remaster": (45, ("Remaster this image at higher fidelity. Keep the original art direction, palette, "
                               "character designs, camera and geometry. Refine edges, shadows and surface detail.")),
    "Photorealistic remake": (90, ("Recreate the same scene as a photograph with realistic materials, reflections "
                                   "and natural lighting. Keep every subject, pose and camera angle in place.")),
    "HD texture upgrade": (35, ("Add fine material textures and crisp surface detail. Preserve the silhouettes, "
                                "lighting, color palette and composition.")),
}

# Display name, instructions, recommended strength, requires a reference.
ADAPTERS = {
    **{name: ("ForceEdit", (f"Try {MODELS[key].steps} steps. Use “Edit this image” at the same size to carry "
                            "protected details into the next edit."), 1., True) for key, name in FORCEEDIT.items()},
    "Fibo-2.0-Anime-LoRA-ComfyUI.safetensors": (
        "Anime", ("For illustration. Start the style_medium field of a JSON prompt with fibo_seinen_style. "
                  "Non-commercial use under the Fibo terms."), .7, False),
    "qwen-image-2.1-qma-camera-angles.safetensors": (
        "Camera angles", ("Move the camera. Try 30 steps and guidance 3. Example prompt:\n"
                          "<qma> front-left quarter view low-angle shot close-up"), 1., True),
    "chatrlabs-omni-lora-v0.2-bf16.safetensors": (
        "Omni v0.2", ("Improves natural anatomy and prompt adherence for Qwen Image 2.1. "
                      "Trained for 35 steps, guidance 5 and strength 1.0. Qwen research licence; "
                      "check commercial use terms."), 1.0, False),
}


def adapter(name):
    return ADAPTERS.get(name, (Path(name).stem, "Local file. Check it matches this model and uses ComfyUI keys.", 1., False))


def jobs(models, runs, tuning):
    for key in models:
        variants = (True, False) if tuning[key].get("compare") and tuning[key].get("lora") else (False,)
        for base in variants:
            for run in range(runs):
                yield key, run, base


def combinations(settings, steps, guidance, strengths):
    def values(text, cast, minimum, maximum):
        numbers = list(dict.fromkeys(cast(n.strip()) for n in text.split(",")))
        if not all(minimum <= n <= maximum for n in numbers):
            raise ValueError(f"Use values from {minimum} to {maximum}.")
        return numbers

    counts = values(steps, int, 2 if settings.get("pab") else 1, 100)
    scales = values(guidance, float, 1, 20)
    weights = values(strengths, float, .05, 2) if settings.get("lora") else [None]
    if settings.get("negative") and 1 in scales:
        raise ValueError("A negative prompt requires guidance above 1.")
    if not 2 <= len(counts) * len(scales) * len(weights) <= 24:
        raise ValueError("Choose 2–24 combinations.")
    return [{"steps": n, "cfg": cfg, **({"strength": weight} if weight else {})}
            for n, cfg, weight in product(counts, scales, weights)]


def with_negative(settings, negative):
    settings = settings.copy()
    if negative:
        settings["negative"] = ", ".join(filter(None, (negative, settings.get("negative"))))
        if settings["cfg"] == 1:
            settings["cfg"] = 2
    return settings


def result_settings(info, name, *, editing=False):
    key = name.partition("-")[0]
    settings = with_negative(info.get("tuning", {}).get(key, defaults()[key]), None if editing else info.get("negative"))
    settings.pop("compare", None)
    if info.get("grid"):
        index = int(name.removesuffix("-base").partition("-")[2] or 1) - 1
        values = info["grid"][index]
        settings.update({k: values[k] for k in ("steps", "cfg", "strength") if k in values})
    if name.endswith("-base"):
        settings.pop("lora", None)
        settings.pop("strength", None)
        settings.pop("pab", None)
    return settings


def image_size(image):
    ratio = image.width() / image.height()
    if not .25 <= ratio <= 4:
        raise ValueError("Choose an image between 1:4 and 4:1.")
    width = round(32 * math.sqrt(ratio)) * 32
    return proportional_size(image, width)


def proportional_size(image, width):
    ratio = image.width() / image.height()
    width = max(math.ceil(256 * ratio), min(width, math.floor(2048 * ratio)))
    return width, round(width / ratio)


def engine_size(width, height):
    return ((width + 31) // 32 * 32, (height + 31) // 32 * 32)


def trim(image, width, height):
    return image.copy((image.width() - width) // 2, (image.height() - height) // 2, width, height)


def framed(source, width, height):
    # Keep the requested crop centered inside the engine's 32-pixel grid.
    w, h = engine_size(width, height)
    image = QImage(w, h, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.white)
    scale = max(width / source.width(), height / source.height())
    rect = QRectF(0, 0, source.width() * scale, source.height() * scale)
    rect.moveCenter(QPointF((w - width) // 2 + width / 2, (h - height) // 2 + height / 2))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.drawImage(rect, source)
    painter.end()
    return image


def canvas_image(source, size, expand):
    if expand:
        return extend(source, *size)[0]
    return trim(framed(source, *size), *size)


def defaults():
    return {key: {"steps": model.steps, "cfg": model.cfg} for key, model in MODELS.items()}


def spin(name, low, high, step=1):
    field = QSpinBox(objectName="imageSetting", accessibleName=name, keyboardTracking=False)
    field.setRange(low, high)
    field.setSingleStep(step)
    return field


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
    files = pyqtSignal(list)
    submitted = pyqtSignal()

    def keyPressEvent(self, event):
        if (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier)):
            if not event.isAutoRepeat():
                self.submitted.emit()
            return
        super().keyPressEvent(event)

    def insertFromMimeData(self, data):
        if data.hasUrls() and data.urls()[0].isLocalFile():
            self.files.emit([u.toLocalFile() for u in data.urls() if u.isLocalFile()])
        elif data.hasImage():
            self.attached.emit(QImage(data.imageData()))
        else:
            super().insertFromMimeData(data)


def read_image(path):
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    return reader.read()


def input_size(path):
    reader = QImageReader(str(path))
    size = reader.size()
    if reader.transformation() & QImageIOHandler.Transformation.TransformationRotate90:
        size.transpose()
    return size


@dataclass(eq=False)
class Generation:
    folder: Path
    info: dict
    source: QImage
    mask: QImage
    references: list
    batch: list
    skipped: list


class Images(QSplitter):
    finished = pyqtSignal()
    files_finished = pyqtSignal()
    file_progress = pyqtSignal(str, str, int)

    def __init__(self, host):
        super().__init__(Qt.Orientation.Horizontal, childrenCollapsible=False)
        self.host = host
        self.engine = Engine()
        self.background = Background()
        self.file_tasks = {}
        self.file_progress.connect(self.show_file_progress)
        self.cancelled = threading.Event()
        self.idle = QTimer(self, singleShot=True, interval=180_000, timeout=self.release)
        self.clock = QTimer(self, interval=500, timeout=self.tick)
        self.active = False
        self.running = None
        self.pending = []
        self.upscaling = None
        self.outcomes = {}
        self.stream = None
        self.source = QImage()
        self.mask = QImage()
        self.references = []
        self.batch = []
        self.filename = ""
        self.sweep = []
        self.parent_edit = None
        self.records = {}
        self.anchor = None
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
        self.history = QListWidget(objectName="imageHistory", accessibleName="Image sessions",
                                   horizontalScrollBarPolicy=Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
                                   textElideMode=Qt.TextElideMode.ElideRight)
        self.history.itemClicked.connect(self.restore)
        self.history.itemActivated.connect(self.restore)
        self.history.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history.customContextMenuRequested.connect(self.session_menu)
        self.new = button("New session", self.reset)
        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(0, 10, 0, 0)
        side.addLayout(row(QLabel("Sessions", objectName="blanktitle"), None, self.new))
        self.session_type = QComboBox(accessibleName="Session type")
        self.session_type.addItems(["All sessions", "Generations", "Saved setups", "Favorites"])
        self.groups = QComboBox(accessibleName="Session group")
        self.groups.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.groups.setMinimumWidth(90)
        self.session_type.currentIndexChanged.connect(self.filter_history)
        self.groups.currentIndexChanged.connect(self.filter_history)
        side.addWidget(self.session_type)
        side.addWidget(self.groups)
        self.back = button("Previous", self.previous, "linkbtn")
        self.back.setToolTip("Return to the result this edit started from.")
        side.addLayout(row(self.back, None, button("Branches…", self.branches, "linkbtn")))
        side.addWidget(QLabel("Right-click to rename, group or delete.", wordWrap=True, objectName="muted"))
        side.addWidget(self.history)

        self.controls = QWidget()
        form = QVBoxLayout(self.controls)
        form.setContentsMargins(14, 12, 14, 12)
        form.setSpacing(5)
        self.title = QLabel("Create an image", objectName="modelTitle")
        self.save = button("Save setup…", self.save_setup, "linkbtn")
        form.addLayout(row(self.title, None, button("Presets…", self.presets, "linkbtn"), self.save))
        self.prompt = Prompt(objectName="imagePrompt", accessibleName="Prompt", tabChangesFocus=True)
        self.prompt.setMinimumHeight(100)
        self.prompt.setMaximumHeight(130)
        self.prompt.attached.connect(self.attach)
        self.prompt.files.connect(self.load_files)
        form.addWidget(self.prompt, 1)
        self.negative = QLineEdit(placeholderText="Negative prompt · what to avoid", accessibleName="Negative prompt",
                                  clearButtonEnabled=True)
        self.negative.setToolTip("Applies to all selected models, in addition to any model-specific negative prompt.")
        self.suggest = button("Write prompt", self.suggest_prompt, "linkbtn")
        self.suggest.setStyleSheet("QPushButton:disabled { color: #a4a7a9; }")
        self.suggest.setToolTip("Use local uncensored Qwen3-VL 4B to write a prompt from your description. "
                                 "Review it before using it.")
        form.addLayout(row(self.negative, self.suggest))
        self.guidance_hint = QLabel("Negative prompt: guidance 1 will run at 2.", objectName="muted", wordWrap=True)
        form.addWidget(self.guidance_hint)
        self.suggestion = QPlainTextEdit(accessibleName="Suggested prompt", tabChangesFocus=True)
        self.suggestion.setFixedHeight(148)
        self.use_suggestion = button("Use prompt", self.accept_suggestion)
        self.discard = button("Discard", self.clear_suggestion, "linkbtn")
        form.addWidget(self.suggestion)
        form.addLayout(row(None, self.discard, self.use_suggestion))
        self.clear_suggestion()
        self.thumb = QLabel()
        self.add = button("Add image…", self.choose)
        self.remove = button("Remove", lambda: self.attach(QImage(), clear=True), "linkbtn")
        self.hint = QLabel("or drop / paste", objectName="muted")
        self.preview = button("Preview crop", lambda: self.inspect(None, preview=True), "linkbtn")
        self.preview.hide()
        form.addLayout(row(self.thumb, self.add, self.hint, None, self.preview, self.remove))
        self.batch_button = button("", self.review_batch, "linkbtn")
        form.addWidget(self.batch_button)
        self.edit_tools = QWidget()
        tools_layout = QVBoxLayout(self.edit_tools)
        tools_layout.setContentsMargins(0, 0, 0, 0)
        self.paint = button("Paint mask…", self.paint_mask)
        self.refs = button("References…", self.manage_references)
        tools_layout.addLayout(row(self.paint, self.refs, None))
        self.expand = QCheckBox("Extend edges")
        self.expand.setToolTip("Outpaint: fit the full picture and generate the extra space around it.")
        self.expand.toggled.connect(self.change_extension)
        self.amount = QSlider(Qt.Orientation.Horizontal, accessibleName="Edit strength")
        self.amount.setRange(1, 100)
        self.amount.setValue(100)
        self.amount.setToolTip("Lower values start closer to the original. Extend edges always fills new space at 100%.")
        self.amount.valueChanged.connect(self.update_action)
        self.percent = QLabel("100%")
        tools_layout.addLayout(row(QLabel("Edit strength", objectName="caption"), self.amount, self.percent, self.expand))
        form.addWidget(self.edit_tools)
        self.shape = QComboBox(objectName="canvasPreset", accessibleName="Canvas preset")
        self.shape.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.shape.activated.connect(self.preset)
        self.wide = spin("Width in pixels", 256, 2048, 32)
        self.high = spin("Height in pixels", 256, 2048, 32)
        for field in (self.wide, self.high):
            field.setFixedWidth(field.fontMetrics().horizontalAdvance("0000") + 43)
            field.setToolTip(f"{field.accessibleName()} (256–2048)")
            field.valueChanged.connect(self.custom_size)
        sizes = row(QLabel("Canvas", objectName="caption"), self.shape, self.wide, QLabel("×"), self.high)
        sizes.setSpacing(4)
        sizes.setStretch(1, 1)
        form.addLayout(sizes)
        self.crop_note = QLabel(objectName="muted")
        self.match_ratio = button("Fit full image", lambda: self.set_size(*proportional_size(self.source, self.wide.value())),
                                  "linkbtn")
        form.addLayout(row(self.crop_note, None, self.match_ratio))
        self.runs = spin("Runs per model", 1, 12)
        self.runs.setFixedWidth(self.runs.fontMetrics().horizontalAdvance("00") + 43)
        self.runs.setToolTip("Make this many variations with each model. Each run adds one to the seed.")
        self.runs.valueChanged.connect(self.update_action)
        self.seed = QLineEdit(placeholderText="Random", accessibleName="Seed", clearButtonEnabled=True)
        self.seed.setValidator(QIntValidator(0, 2147483647, self.seed))
        self.seed.setMaximumWidth(115)
        self.seed.setToolTip("Starting number for repeatable variations. Clear for a random start.")
        form.addLayout(row(QLabel("Runs per model", objectName="caption"), self.runs, None,
                            QLabel("Seed", objectName="caption"), self.seed))
        self.compare_settings = button("Compare settings…", self.configure_grid, "linkbtn")
        self.clear_grid = button("Clear grid", self.model_changed, "linkbtn")
        form.addLayout(row(None, self.compare_settings, self.clear_grid, None))
        form.addWidget(QFrame(objectName="rule"))
        self.all = button("Select all", self.select_all, "linkbtn")
        self.search = QLineEdit(placeholderText="Find model or tool", accessibleName="Filter image models",
                                clearButtonEnabled=True)
        self.search.setToolTip("Search by model, format or publisher. Filtering keeps your selection.")
        form.addLayout(row(QLabel("Models", objectName="blanktitle"), self.search, self.all))
        self.file_status = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText)
        self.file_status.hide()
        form.addWidget(self.file_status)
        self.filter_note = QLabel(wordWrap=True, objectName="muted")
        self.filter_note.hide()
        form.addWidget(self.filter_note)
        self.models = {}
        self.tuners = {}
        self.model_rows = {}
        self.model_list = QVBoxLayout()
        self.model_list.setSpacing(1)
        form.addLayout(self.model_list)
        for key, title in TITLES.items():
            if key in MODELS:
                label = self.models[key] = QCheckBox(objectName="imageModel")
                label.toggled.connect(self.model_changed)
            else:
                label = QLabel(title, objectName="muted")
            action = self.tuners[key] = button("", lambda _, k=key: self.model_action(k), "linkbtn")
            more = button("⋯", lambda _, k=key: self.model_menu(k), "modelMore")
            more.setAccessibleName(f"{title} options")
            more.setToolTip("Model details and file options")
            line = self.model_rows[key] = QWidget()
            items = row(label, None, action, more)
            items.setContentsMargins(0, 0, 0, 0)
            items.setSpacing(2)
            line.setLayout(items)
            line.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            line.customContextMenuRequested.connect(lambda pos, k=key: self.model_menu(k, pos))
            self.model_list.addWidget(line)
        self.search.textChanged.connect(self.filter_models)
        form.addStretch()
        self.prompt.textChanged.connect(self.update_action)
        self.negative.textChanged.connect(self.update_action)
        self.seed.textChanged.connect(self.update_action)
        self.form_scroll = scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        scroll.setWidget(self.controls)
        panel = QFrame(objectName="center")
        form_box = QVBoxLayout(panel)
        form_box.setContentsMargins(0, 0, 0, 14)
        form_box.addWidget(scroll)
        self.message = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText)
        self.message.setContentsMargins(20, 0, 20, 0)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form_box.addWidget(self.message)
        self.activity = QLabel(objectName="muted", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.activity.setContentsMargins(20, 0, 20, 0)
        self.activity.hide()
        form_box.addWidget(self.activity)
        self.progress_bar = QProgressBar(textVisible=False)
        self.progress_bar.setFixedHeight(5)
        self.progress_bar.hide()
        form_box.addWidget(self.progress_bar)
        self.go = button("Generate", self.generate, "primary")
        self.go.setMinimumHeight(40)
        self.prompt.submitted.connect(self.go.click)
        self.prompt.setToolTip("Enter to generate · Shift+Enter for a new line")
        self.go.setToolTip(self.prompt.toolTip())
        self.stop = button("Cancel", self.cancel)
        self.stop.hide()
        actions = row(self.go, self.stop)
        actions.setContentsMargins(20, 0, 20, 0)
        form_box.addLayout(actions)
        panel.setMinimumWidth(376)
        self.addWidget(panel)
        self.gallery = QWidget()
        self.columns = 1
        self.tile_ratio = 1.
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
        self.splitterMoved.connect(lambda: self.arrange())
        self.setAcceptDrops(True)
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(keys, self, context=Qt.ShortcutContext.WidgetWithChildrenShortcut, activated=self.go.click)
        self.reset()

    def showEvent(self, event):
        super().showEvent(event)
        if not self.active:
            self.refresh_models()
            self.load_history()
            self.prompt.setFocus()

    def configure(self):
        if self.active or self.file_tasks:
            return False
        if self.active:
            return False
        dialog = QDialog(self, windowTitle="Local image setup")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("ComfyUI", objectName="blanktitle"))
        layout.addWidget(QLabel("Studio starts ComfyUI offline when you generate and stops it when idle."))
        fields = {}

        def use(folder):
            folder = Path(folder)
            if (folder / "ComfyUI" / "main.py").is_file() and not (folder / "main.py").is_file():
                folder /= "ComfyUI"
            if fields["comfy"].text() != str(folder):
                fields["comfy"].setText(str(folder))
                fields["python"].setText(python_for(folder))
                fields["models"].setText(str(folder / "models"))

        def run(title, task):
            progress = SetupTask(dialog, title, task)
            result = progress.result if progress.exec() else None
            progress.deleteLater()
            return result

        def find():
            matches = run("Find ComfyUI", lambda report, stop: find_comfy(search_roots(), report, stop))
            if matches is None:
                return
            if not matches:
                QMessageBox.information(dialog, "Find ComfyUI", "No installation found. Choose a folder manually or install ComfyUI.")
                return
            path, selected = QInputDialog.getItem(dialog, "Find ComfyUI", "Choose an installation you trust:",
                                                  list(map(str, matches)), editable=False)
            if selected:
                use(path)

        managed = managed_folder()

        def install_new():
            if (managed / "main.py").is_file():
                use(managed)
                return
            answer = QMessageBox.question(dialog, "Install ComfyUI",
                                          f"Install ComfyUI and a separate Python environment in\n{managed}?\n\n"
                                          "Downloads several GB from GitHub, PyPI and PyTorch. Models are downloaded separately.",
                                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                          QMessageBox.StandardButton.No)
            if answer == QMessageBox.StandardButton.Yes and run(
                    "Install ComfyUI", lambda report, stop: install_comfy(managed, report, stop)):
                use(managed)
                shared.setChecked(False)
                managed_button.setText("Use Studio copy")

        managed_button = button("Use Studio copy" if (managed / "main.py").is_file() else "Install ComfyUI…", install_new)
        layout.addLayout(row(button("Find ComfyUI…", find), managed_button, None))
        for key, title in (("comfy", "ComfyUI folder"), ("python", "Python executable for ComfyUI"),
                           ("models", "Models folder")):
            field = QLineEdit(self.settings.value(key, ""), accessibleName=title)
            fields[key] = field

            def choose(_, name=key, label=title, edit=field):
                path = (QFileDialog.getOpenFileName(dialog, label)[0] if name == "python"
                        else QFileDialog.getExistingDirectory(dialog, label))
                if path and name == "comfy":
                    use(path)
                elif path:
                    edit.setText(path)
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
            if (install.comfy / ".polystudio-cpu").is_file():
                lines.append("No supported GPU detected during installation. Generation will run on CPU.")
            for key, model in MODELS.items():
                missing = install.missing(key)
                lines.append(f"{model.name}  ·  {'Missing' if missing else 'Ready'}")
                lines.extend(missing or model.files())
            details.setPlainText("\n".join(lines))
            port.setEnabled(shared.isChecked())
            ok.setEnabled(not problem and (not shared.isChecked() or (port.text().isdecimal() and port.hasAcceptableInput())))
            return install

        layout.addWidget(QLabel("Save these paths, then download missing files beside each model in Images.", objectName="muted"))
        layout.addWidget(details)
        ok = button("Save", dialog.accept, "primary")
        layout.addLayout(row(None, button("Cancel", dialog.reject), ok))
        for field in fields.values():
            field.textChanged.connect(check)
        shared.toggled.connect(check)
        port.textChanged.connect(check)
        if not fields["comfy"].text():
            for folder in (managed, Path.home() / "ComfyUI", Path.home() / "Documents/ComfyUI",
                           Path.home() / "ComfyUI_windows_portable/ComfyUI"):
                if (folder / "main.py").is_file():
                    use(folder)
                    break
        check()
        fit_dialog(dialog, 640, 620)
        accepted = dialog.exec()
        if accepted:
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
        return accepted

    def find_model(self):
        self.search.setFocus()
        self.search.selectAll()
        self.form_scroll.verticalScrollBar().setValue(self.search.y() - 10)

    def filter_models(self):
        words = self.search.text().lower().split()
        for key, line in self.model_rows.items():
            text = TITLES[key] + (" " + MODELS[key].release() if key in MODELS else "")
            if self.missing_files[key]:
                text += " manual" if key == "minimax" else " to download"
            else:
                text += " installed"
            line.setVisible(all(word in text.lower() for word in words))
        self.update_action(editing=False)

    def file_conflict(self, key, names):
        return key in self.file_tasks or any(set(names).intersection(files) for files, _ in self.file_tasks.values())

    def model_details(self, key, *, download=False):
        dialog = ModelDetails(self, key)
        direct = download and dialog.missing == self.missing_files[key] and dialog.missing and dialog.action.isEnabled()
        start = direct or dialog.exec()
        dialog.deleteLater()
        if not start:
            return
        if self.install.problem():
            self.setup.click()
            return
        task = fetch if dialog.missing else verify
        names = dialog.missing or dialog.names
        folder = self.install.models
        stop = threading.Event()
        self.file_tasks[key] = names, stop
        self.setup.setEnabled(False)
        self.file_status.hide()
        self.show_file_progress(key, "Starting…", 0)

        def done(error):
            del self.file_tasks[key]
            self.setup.setEnabled(not self.active and not self.file_tasks)
            self.refresh_models(select_default=False)
            if isinstance(error, InterruptedError):
                message = "Download cancelled. Resume any time." if task == fetch else "Check cancelled."
            elif error:
                message = str(error)
            else:
                message = "Download complete." if task == fetch else "Checksums match."
            self.file_status.setText(f"{TITLES[key]}: {message}")
            self.file_status.show()
            if not self.pictures and self.source.isNull():
                self.display()
            if not self.file_tasks:
                self.files_finished.emit()

        def report(text, percent):
            self.file_progress.emit(key, text, percent)

        self.background.run(lambda: task(folder, names, report, stop.is_set), done)

    def show_file_progress(self, key, text, percent):
        action = self.tuners[key]
        action.setIcon(QIcon())
        action.setText("Cancelling…" if self.file_tasks[key][1].is_set() else f"Cancel {percent}%")
        action.setToolTip(text)
        action.setAccessibleName(f"Cancel file task for {TITLES[key]}: {text}")

    def model_in_use(self, key):
        return key in self.file_tasks or any(run and key in run.info["models"] for run in (self.running, *self.pending))

    def model_menu(self, key, pos=None):
        line = self.model_rows[key]
        menu = QMenu(self)
        menu.addAction("Model details…", lambda: self.model_details(key))
        if key in MODELS and not self.install.problem() and not self.install.missing(key):
            remove = menu.addAction("Move model weights to Trash…", lambda: self.remove_model(key))
            remove.setEnabled(not self.model_in_use(key))
        menu.exec(line.mapToGlobal(pos or line.rect().bottomRight()))
        menu.deleteLater()

    def remove_model(self, key):
        path = self.install.models / MODELS[key].files()[0]
        if self.model_in_use(key) or self.install.problem() or self.install.missing(key):
            return
        question = (f"Move the weights for {TITLES[key]} to Trash?\n\n{path}\n\n"
                    "The encoder, decoder, adapters and saved images will stay in place.")
        if QMessageBox.question(self, "Remove image model", question, QMessageBox.StandardButton.Yes |
                                QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        if not QFile.moveToTrash(str(path))[0]:
            QMessageBox.warning(self, "Remove image model", f"Couldn’t move {path} to Trash.")
        self.refresh_models(select_default=False)
        if not self.pictures:
            self.display()

    def refresh_models(self, *, select_default=True):
        problem = self.install.problem()
        self.missing_files = missing = {key: self.install.missing(key) for key in TITLES}
        order = {key: i for i, key in enumerate(TITLES)}
        keys = sorted(TITLES, key=lambda k: (k in EXTRAS, bool(missing[k]), order[recipe(k)]))
        for i, key in enumerate(keys):
            if self.model_list.itemAt(i).widget() != self.model_rows[key]:
                self.model_list.insertWidget(i, self.model_rows[key])
            family = recipe(key)
            needs_image = family == "edit" and self.source.isNull()
            if key in MODELS:
                box = self.models[key]
                model = MODELS[key]
                settings = self.tuning[key]
                steps, cfg = settings["steps"], settings["cfg"]
                label = f"{TITLES[family]} · {model.precision().split()[0]}"
                if lora := settings.get("lora"):
                    label += f"\n{adapter(lora)[0][:19]} · {settings['strength']:g}×"
                if settings.get("control"):
                    label += f"\nControlNet {settings['control']:g}"
                box.setText(label)
                box.setToolTip("\n".join([model.release(), f"{steps} steps  ·  Guidance {cfg:g}", *model.files()]))
                box.setEnabled(not (problem or missing[key] or needs_image))
                if not box.isEnabled():
                    box.setChecked(False)
            if key in self.file_tasks:
                continue
            action = self.tuners[key]
            action.setIcon(QIcon())
            if problem:
                text = tip = "Set up…"
            elif missing[key]:
                if key == "minimax":
                    text = tip = "Manual…"
                else:
                    size = sum(remaining(self.install.models, n) for n in missing[key])
                    text = gb(size) if size else "Resume"
                    tip = "Download missing files · " + text
                    action.setIcon(icon("download", "#ff9a68"))
                    action.setIconSize(QSize(14, 14))
            elif key in EXTRAS:
                text, tip = "Installed", "Show file details"
            elif needs_image:
                text = tip = "Add image…"
            else:
                text = "ControlNet…" if settings.get("control") else f"{steps} step{'s' if steps != 1 else ''}…"
                tip = f"Tune steps, guidance ({cfg:g}) and LoRA" + (" · ControlNet" if family == "qwen" else "")
            action.setText(text)
            action.setAccessibleName(f"{TITLES[key]}: {tip}")
            action.setToolTip(tip)
        if select_default and not self.selected():
            for key, box in self.models.items():
                if box.isEnabled() and key != "minimax":
                    box.setChecked(True)
                    break
        if not self.active and not self.engine.process:
            self.state.setText("Setup needed" if problem else self.ready_text())
        self.filter_models()

    def model_action(self, key):
        if key in self.file_tasks:
            self.file_tasks[key][1].set()
            self.tuners[key].setText("Cancelling…")
            return
        if self.install.problem():
            return self.setup.click()
        if self.missing_files[key] or key in EXTRAS or self.install.missing(key):
            return self.model_details(key, download=bool(self.missing_files[key]))
        self.tune(key)

    def tune(self, key):
        family = recipe(key)
        if family == "edit" and self.source.isNull():
            self.choose()
            if not self.source.isNull():
                self.models[key].setChecked(True)
            return
        model = MODELS[key]
        dialog = QDialog(self, windowTitle="Generation settings")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"{MODELS[family].name} · {model.release()}", objectName="modelTitle"))
        settings = self.tuning[key]
        steps = spin("Steps", 1, 100)
        steps.setValue(settings["steps"])
        steps.setEnabled(family != "turbo")
        layout.addLayout(row(QLabel("Steps", objectName="blanktitle"), None, steps))
        layout.addWidget(QLabel("Each step refines the image. More steps take longer and may not improve it."
                                + (" This model has a fixed eight-step schedule." if family == "turbo" else ""),
                                wordWrap=True, objectName="muted"))
        cfg = QDoubleSpinBox(objectName="imageSetting", accessibleName="Prompt guidance", decimals=1, singleStep=.5)
        cfg.setRange(1, 20)
        cfg.setValue(settings["cfg"])
        layout.addLayout(row(QLabel("Prompt guidance (CFG)", objectName="blanktitle"), None, cfg))
        layout.addWidget(QLabel("Higher values push harder toward the prompt. They can slow rendering or distort the image. "
                                "Start with the model default.", wordWrap=True, objectName="muted"))
        negative = QLineEdit(settings.get("negative", ""), accessibleName="Negative prompt",
                             placeholderText="What to avoid, e.g. text, watermark", clearButtonEnabled=True)
        layout.addLayout(row(QLabel("Also avoid for this model", objectName="caption"), negative))
        guide = QLabel("Raise guidance above 1 to use a negative prompt.", objectName="muted")
        layout.addWidget(guide)
        if family == "qwen":
            control = QDoubleSpinBox(accessibleName="ControlNet strength", decimals=2, singleStep=.1)
            control.setRange(0, 2)
            control.setSpecialValueText("Off")
            control.setValue(settings.get("control", 0))
            layout.addLayout(row(QLabel("Keep edges · ControlNet"), control, None,
                                 button("ControlNet files…", lambda: self.model_details("edges"), "linkbtn")))
            layout.addWidget(QLabel("Guide the edit with the original outlines. Try 0.8. Requires the Union patch.",
                                    wordWrap=True, objectName="muted"))
        layout.addWidget(QFrame(objectName="rule"))
        folder = self.install.models / "loras" / family
        lora = QComboBox(accessibleName="LoRA")
        lora.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        strength = QDoubleSpinBox(objectName="imageSetting", accessibleName="LoRA strength", decimals=2, singleStep=.1)
        strength.setRange(.05, 2)
        note = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText,
                      textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        compare = QCheckBox("Also generate without this LoRA using the same seed")
        compare.setChecked(settings.get("compare", False))
        preserve = QCheckBox("Protect unchanged areas across edits")
        preserve.setChecked(settings.get("pab", settings.get("lora") not in FORCEEDIT.values()))
        preserve.setToolTip("ForceEdit Progressive Anchor Blending. Turn off to use just the LoRA.")
        apply = button("Apply", dialog.accept, "primary")

        def explain():
            name = lora.currentData()
            force = bool(name and name == FORCEEDIT.get(family))
            preserve.setVisible(force)
            steps.setMinimum(2 if force and preserve.isChecked() else 1)
            guide.setVisible(cfg.value() <= 1)
            negative.setEnabled(cfg.value() > 1 or bool(negative.text()))
            strength.setEnabled(bool(name))
            compare.setEnabled(bool(name))
            missing = name and not (folder / name).is_file()
            needs_image = name and adapter(name)[3] and self.source.isNull()
            note.setText("File missing. Restore it in the LoRA folder or select Off." if missing else
                         "Add a reference image before using this LoRA." if needs_image else
                         adapter(name)[1] if name else
                         "A LoRA changes a model’s style or editing behavior. To add one, put a compatible "
                         "ComfyUI .safetensors file in this model’s folder and click Refresh.")
            lora.setToolTip(name or str(folder))
            apply.setEnabled(not (missing or needs_image or (negative.text().strip() and cfg.value() <= 1)))

        def refresh():
            current = lora.currentData() if lora.count() else settings.get("lora")
            lora.clear()
            lora.addItem("Off")
            for name in self.install.loras(key):
                lora.addItem(adapter(name)[0], name)
            if current:
                index = lora.findData(current)
                if index < 0:
                    lora.addItem(f"Missing: {current}", current)
                    index = lora.count() - 1
                lora.setCurrentIndex(index)
            explain()

        def open_folder():
            try:
                folder.mkdir(parents=True, exist_ok=True)
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
            except OSError as error:
                QMessageBox.warning(dialog, "LoRA folder", str(error))

        layout.addLayout(row(QLabel("LoRA", objectName="blanktitle"), None, button("Open LoRA folder", open_folder),
                             button("Refresh", refresh)))
        choices = row(lora, QLabel("Strength", objectName="caption"), strength)
        choices.setStretch(0, 1)
        layout.addLayout(choices)
        layout.addWidget(note)
        layout.addWidget(preserve)
        layout.addWidget(compare)
        layout.addStretch()
        refresh()
        strength.setValue(settings.get("strength", 1.))
        lora.currentIndexChanged.connect(explain)
        preserve.toggled.connect(explain)
        lora.activated.connect(lambda: strength.setValue(adapter(lora.currentData() or "")[2]))
        cfg.valueChanged.connect(explain)
        negative.textChanged.connect(explain)

        def reset():
            steps.setValue(model.steps)
            if family == "qwen":
                control.setValue(0)
            cfg.setValue(model.cfg)
            negative.clear()
            lora.setCurrentIndex(0)
            preserve.setChecked(True)
            compare.setChecked(False)

        apply.setDefault(True)
        layout.addLayout(row(button("Reset to defaults", reset), None, button("Cancel", dialog.reject), apply))
        fit_dialog(dialog, 495, 505)
        if dialog.exec():
            values = {"steps": steps.value(), "cfg": cfg.value()}
            if family == "qwen" and control.value():
                values["control"] = control.value()
            if negative.text().strip():
                values["negative"] = negative.text().strip()
            if lora.currentData():
                values.update(lora=lora.currentData(), strength=strength.value(), compare=compare.isChecked())
                if lora.currentData() == FORCEEDIT.get(family):
                    values["pab"] = preserve.isChecked()
            self.tuning[key] = values
            self.sweep = []
            self.refresh_models()
        dialog.deleteLater()

    def selected(self):
        return [key for key, box in self.models.items() if box.isChecked()]

    def model_changed(self):
        self.sweep = []
        self.update_action()

    def configure_grid(self):
        if len(self.selected()) != 1:
            QMessageBox.information(self, "Compare settings", "Select one model to compare its settings.")
            return
        key, = self.selected()
        settings = with_negative(self.tuning[key], self.negative.text().strip())
        dialog = QDialog(self, windowTitle="Compare settings")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(MODELS[key].name, objectName="modelTitle"))
        layout.addWidget(QLabel("Separate values with commas. Every combination uses the same seed."))

        def values(field):
            unique = dict.fromkeys(entry[field] for entry in self.sweep if field in entry)
            return ", ".join(map(str, unique)) if unique else f"{settings.get(field, 1):g}"

        steps = QLineEdit(values("steps"), accessibleName="Step values")
        steps.setEnabled(recipe(key) != "turbo")
        cfg = QLineEdit(values("cfg"), accessibleName="Guidance values")
        strength = QLineEdit(values("strength"), accessibleName="LoRA strength values")
        strength.setEnabled(bool(settings.get("lora")))
        for label, field in (("Steps", steps), ("Guidance", cfg), ("LoRA strength", strength)):
            layout.addLayout(row(QLabel(label), field))
        note = QLabel("Example: 8, 12, 16 steps and 1, 2 guidance makes 6 images.", objectName="muted")
        layout.addWidget(note)
        apply = button("Use grid", dialog.accept, "primary")

        def validate():
            try:
                options = combinations(settings, steps.text(), cfg.text(), strength.text())
            except ValueError as error:
                note.setText(str(error))
                apply.setEnabled(False)
            else:
                note.setText(f"{len(options)} combinations · One image each, using the selected adapter if enabled.")
                apply.setEnabled(True)

        for field in (steps, cfg, strength):
            field.textChanged.connect(validate)
        apply.setEnabled(False)
        if self.sweep:
            validate()
        layout.addLayout(row(None, button("Cancel", dialog.reject), apply))
        if dialog.exec():
            self.sweep = combinations(settings, steps.text(), cfg.text(), strength.text())
            self.update_action()
        dialog.deleteLater()

    def select_all(self):
        select = self.all.text() == "Select all"
        for key, box in self.models.items():
            if box.isEnabled() and key != "minimax" and not self.model_rows[key].isHidden():
                box.setChecked(select)

    def update_action(self, *, editing=True):
        if editing:
            self.follow_batch = False
        if not self.active:
            self.activity.hide()
        self.percent.setText(f"{self.amount.value()}%")
        masked = not self.mask.isNull()
        self.paint.setText("Edit mask…" if masked else "Paint mask…")
        self.refs.setText(f"References ({len(self.references)})…" if self.references else "References…")
        self.paint.setEnabled(not self.expand.isChecked())
        self.expand.setEnabled(not masked)
        self.batch_button.setVisible(bool(self.batch))
        skipped = sum(bool(self.batch_problem(size)) for _, size in self.batch)
        fits = self.expand.isChecked() and bool(self.batch_problem(self.source.size()))
        if self.batch and fits:
            skipped += 1
        files = 1 + len(self.batch) - skipped
        self.batch_button.setText(f"Batch · {files} ready" + (f" · {skipped} skipped" if skipped else "") + " · Review…")
        self.runs.setEnabled(not self.sweep)
        self.clear_grid.setVisible(bool(self.sweep))
        self.compare_settings.setText(f"Edit grid · {len(self.sweep)} combinations…" if self.sweep else "Compare settings…")
        n = len(self.selected())
        count = len(self.sweep) or sum(1 for _ in jobs(self.selected(), self.runs.value(), self.tuning))
        blocked = ""
        for key in self.selected():
            name = self.tuning[key].get("lora")
            if name and adapter(name)[3] and self.source.isNull():
                blocked = f"Add an image or turn off {adapter(name)[0]} for {MODELS[key].name}."
            elif name and not (self.install.models / "loras" / recipe(key) / name).is_file():
                blocked = f"Missing LoRA for {MODELS[key].name}. Choose another or turn it off."
        w, h = self.dimensions()
        if masked and self.mask.size() != QSize(w, h):
            blocked = "Size changed. Repaint the mask or return to its original size."
        elif fits and (not self.batch or not files):
            blocked = "Choose a wider or taller canvas to extend the edges."
        elif self.amount.value() < 100 and any(recipe(k) == "turbo" for k in self.selected()):
            blocked = "Qwen Turbo needs 100% edit strength. Use regular Qwen for lower values."
        elif any(self.tuning[k].get("control") for k in self.selected()):
            if self.source.isNull():
                blocked = "Add an image or turn off ControlNet."
            elif self.install.missing("edges"):
                blocked = "Download ControlNet under Models or turn it off."
        if masked or self.expand.isChecked() or self.amount.value() < 100 or self.references:
            if any(self.tuning[k].get("pab") for k in self.selected()):
                blocked = "Turn off ForceEdit protection to use masks, extra references or reduced edit strength."
            if self.models["minimax"].isChecked():
                blocked = "MiniMax doesn’t support these edit tools."
        if self.batch and self.models["minimax"].isChecked():
            blocked = "MiniMax requires individual selection for each input."
        if self.batch and masked:
            blocked = "Paint a mask on one file at a time. Clear the mask to run this batch."
        text = bool(self.prompt.toPlainText().strip())
        self.suggest.setEnabled(not self.active and (text or not self.source.isNull()))
        avoid = bool(self.negative.text().strip())
        self.guidance_hint.setVisible(avoid and not self.sweep and any(self.tuning[k]["cfg"] == 1 for k in self.selected()))
        if avoid and any(entry.get("cfg") == 1 for entry in self.sweep):
            blocked = "Use guidance above 1 in the grid or clear the negative prompt."
        available = [box for key, box in self.models.items() if key != "minimax" and box.isEnabled()]
        visible = [box for box in available if not box.parentWidget().isHidden()]
        hidden = sum(self.model_rows[key].isHidden() for key in self.selected())
        note = "" if any(not line.isHidden() for line in self.model_rows.values()) else "No matching models or tools."
        if hidden:
            note += f" {hidden} selected outside this filter."
        self.filter_note.setText(note.strip())
        self.filter_note.setVisible(bool(note))
        self.all.setText("Clear" if visible and all(box.isChecked() for box in visible) else "Select all")
        self.all.setEnabled(bool(visible))
        total = count * files
        verb = "Queue" if self.active else "Generate"
        self.go.setText(f"{verb} {total} images" if total > 1 else verb)
        valid = not self.seed.text() or (self.seed.text().isdecimal() and self.seed.hasAcceptableInput())
        ratio = .25 <= w / h <= 4
        continuing = self.anchor and self.anchor[0] in self.selected() and self.tuning[self.anchor[0]].get("pab")
        restart = continuing and self.source.size() != QSize(w, h)
        missing_anchor = continuing and not restart and not self.anchor[1].is_file()
        if missing_anchor:
            blocked = "ForceEdit reference missing. Add the PNG again to start a new sequence."
        cancelling = self.active and self.cancelled.is_set()
        self.go.setEnabled(bool(n and text and valid and ratio and not blocked and not cancelling))
        self.save.setEnabled(text and valid and ratio and not missing_anchor and not self.batch)
        self.message.setToolTip("")
        self.message.setText("Use a seed from 0 to 2147483647." if not valid else
                             "Choose a canvas between 1:4 and 4:1." if not ratio else
                             "Choose Image setup to connect ComfyUI." if not n and self.install.problem() else
                             "Download a model or add an image for editing." if not available and not n else
                             "Choose at least one model." if not n else
                             blocked if blocked else
                             "Changing size starts a new ForceEdit sequence." if restart else
                             f"{files} ready · {count} per file · Same canvas and seed." if self.batch else
                             "Every setting uses the same seed. Changing the model or tuning clears the grid." if self.sweep else
                             "Large canvas. Rendering may need more GPU memory." if w * h > 1_600_000 else
                             "Includes matching images with and without LoRA." if count > n * self.runs.value() else
                             "Each run adds 1 to the seed, shared across models." if self.runs.value() > 1 else
                             "One per model, same seed and size." if n > 1 else "")
        self.message.setVisible(bool(self.message.text()))

    def reset(self):
        self.search.clear()
        self.tuning = defaults()
        self.current = None
        self.setup_name = ""
        self.history.setCurrentRow(-1)
        self.prompt.clear()
        self.negative.clear()
        self.seed.clear()
        self.runs.setValue(1)
        for box in self.models.values():
            box.setChecked(False)
        self.attach(QImage(), clear=True)
        self.prompt.setFocus()

    def choose(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add images", "", "Images (*.jpg *.jpeg *.png *.webp *.bmp);;All files (*)")
        self.load_files(paths)

    def load_files(self, paths):
        if not paths:
            return
        for i, path in enumerate(paths):
            image = read_image(path)
            if not image.isNull() and .25 <= image.width() / image.height() <= 4:
                self.attach(image)
                self.filename = Path(path).name
                self.batch = [(p, input_size(p)) for p in paths[:i] + paths[i + 1:]]
                self.update_action()
                return
        QMessageBox.warning(self, "Add image", "Choose a readable image between 1:4 and 4:1.")

    def batch_problem(self, size, canvas=None, expand=None):
        if size.isEmpty():
            return "Unreadable image"
        if not .25 <= size.width() / size.height() <= 4:
            return "Unsupported aspect ratio"
        if expand is None:
            expand, canvas = self.expand.isChecked(), self.dimensions()
        if expand and canvas == proportional_size(size, canvas[0]):
            return "Already fits the canvas"
        return ""

    def review_batch(self):
        dialog = QDialog(self, windowTitle="Batch inputs")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Uncheck queued files to remove them. Incompatible files are skipped."))
        items = QListWidget()
        layout.addWidget(items)
        for i, (path, size) in enumerate([(self.filename, self.source.size()), *self.batch]):
            reason = self.batch_problem(size)
            label = f"Skip · {reason}" if reason else f"{size.width()} × {size.height()}"
            item = QListWidgetItem(f"{Path(path).name} · {label}", items)
            item.setToolTip(str(path))
            if reason:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            elif i:
                item.setCheckState(Qt.CheckState.Checked)
        layout.addLayout(row(None, button("Cancel", dialog.reject), button("Apply", dialog.accept, "primary")))
        if dialog.exec():
            self.batch = [entry for i, entry in enumerate(self.batch, 1)
                          if not items.item(i).flags() or items.item(i).checkState() == Qt.CheckState.Checked]
            self.update_action()
        dialog.deleteLater()

    def paint_mask(self):
        size = self.dimensions()
        image = canvas_image(self.source, size, False)
        dialog = MaskDialog(self, image, self.mask if self.mask.size() == image.size() else QImage())
        if dialog.exec():
            mask = dialog.canvas.mask
            self.mask = QImage() if mask == blank(mask.size()) else mask
            self.update_action()
        dialog.deleteLater()

    def manage_references(self):
        dialog = QDialog(self, windowTitle="Reference images")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Image 1 is your canvas. Add up to three more. For example:\n"
                                "“Keep the layout of image 1 and use the painting style of image 2.”"))
        images = self.references.copy()
        strip = QHBoxLayout()
        layout.addLayout(strip)

        def refresh():
            while strip.count():
                strip.takeAt(0).widget().deleteLater()
            for i, image in enumerate([self.source, *images]):
                tile = QPushButton("Image 1" if not i else f"Remove {i + 1}")
                tile.setIcon(QIcon(QPixmap.fromImage(image)))
                tile.setIconSize(QSize(96, 80))
                if i:
                    tile.clicked.connect(lambda _, index=i - 1: remove(index))
                strip.addWidget(tile)
            add.setEnabled(len(images) < 3)

        def remove(index):
            images.pop(index)
            refresh()

        def choose():
            paths, _ = QFileDialog.getOpenFileNames(dialog, "Add reference", "", "Images (*.jpg *.jpeg *.png *.webp)")
            for path in paths[:3 - len(images)]:
                image = read_image(path)
                if image.isNull():
                    QMessageBox.warning(dialog, "Reference", f"Couldn’t open {path}")
                else:
                    images.append(image)
            refresh()

        add = button("Add reference…", choose)
        layout.addLayout(row(add, None, button("Cancel", dialog.reject), button("Apply", dialog.accept, "primary")))
        refresh()
        if dialog.exec():
            self.references = images
            self.update_action()
        dialog.deleteLater()

    def clear_suggestion(self):
        self.suggestion.clear()
        for widget in (self.suggestion, self.use_suggestion, self.discard):
            widget.hide()

    def accept_suggestion(self):
        text = self.suggestion.toPlainText().strip()
        if text:
            self.prompt.selectAll()
            self.prompt.insertPlainText(text)
            self.clear_suggestion()
            self.prompt.setFocus()

    def suggest_prompt(self):
        if self.active:
            return
        if self.install.missing("assistant"):
            self.model_details("assistant")
            return
        if not self.engine_available():
            return
        image = None if self.source.isNull() else self.source.scaled(
            896, 896, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        goal = self.prompt.toPlainText().strip()
        source = self.source.cacheKey()
        self.clear_suggestion()
        self.state.setText("Qwen3-VL Heretic · Writing prompt")

        def done(result):
            self.stop_engine_task(result if isinstance(result, Exception) else None)
            if self.cancelled.is_set():
                self.message.setText("Suggestion cancelled.")
            elif isinstance(result, Exception):
                self.message.setText(f"Suggestion failed: {result}")
            elif source == self.source.cacheKey() and goal == self.prompt.toPlainText().strip():
                self.suggestion.setPlainText(result)
                for widget in (self.suggestion, self.use_suggestion, self.discard):
                    widget.show()
            self.message.setVisible(bool(self.message.text()))
            self.next_generation()

        def ready(error):
            if error or self.cancelled.is_set():
                done(error)
                return
            self.stage = "Writing a prompt"
            self.background.run(lambda: self.engine.suggest(png(image) if image else None, goal, self.cancelled), done)

        self.start_engine(ready)

    def dragEnterEvent(self, event):
        data = event.mimeData()
        if data.hasImage() or (data.hasUrls() and data.urls()[0].isLocalFile()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.prompt.insertFromMimeData(event.mimeData())
        event.acceptProposedAction()

    def dimensions(self):
        return self.wide.value(), self.high.value()

    def preset(self, index):
        size = self.shape.itemData(index)
        if size:
            self.set_size(*size)
        else:
            self.wide.setFocus()
            self.wide.selectAll()

    def set_size(self, width, height):
        for field, value in ((self.wide, width), (self.high, height)):
            field.blockSignals(True)
            field.setValue(value)
            field.blockSignals(False)
        self.custom_size()

    def change_extension(self, enabled):
        if enabled:
            self.before_extension = self.amount.value()
        self.amount.setEnabled(not enabled)
        self.amount.setValue(100 if enabled else self.before_extension)
        self.custom_size()

    def custom_size(self):
        w, h = size = self.dimensions()
        index = next((i for i in range(self.shape.count()) if self.shape.itemData(i) == size), self.shape.count() - 1)
        self.shape.setCurrentIndex(index)
        crop = not self.source.isNull() and not self.expand.isChecked() and size != proportional_size(self.source, w)
        self.crop_note.setVisible(crop)
        self.match_ratio.setVisible(crop)
        if crop:
            ratio = w * self.source.height() / (h * self.source.width())
            loss = 1 - min(ratio, 1 / ratio)
            self.crop_note.setText(f"Crops {loss:.0%} of {'width' if ratio < 1 else 'height'}" if loss >= .01
                                   else "Slight center crop")
            fit_w, fit_h = proportional_size(self.source, w)
            self.match_ratio.setText(f"Fit full image · {fit_w} × {fit_h}")
        self.update_action()
        if not self.source.isNull() and not self.pictures:
            self.display()

    def attach(self, image, clear=False):
        self.clear_suggestion()
        if not clear:
            try:
                if image.isNull():
                    raise ValueError("Couldn’t read this image. Try a PNG or JPEG.")
                image_size(image)
            except ValueError as error:
                QMessageBox.warning(self, "Add image", str(error))
                return
        self.current = None
        self.setup_name = ""
        self.preview.hide()
        self.parent_edit = None
        self.back.setEnabled(False)
        self.batch = []
        self.filename = ""
        self.sweep = []
        self.pictures = {}
        self.mask = QImage()
        self.references = []
        self.expand.setChecked(False)
        self.amount.setValue(100)
        self.edit_tools.setVisible(not clear)
        self.source = image
        self.anchor = None
        self.add.setText("Add image…" if clear else "Replace…")
        self.title.setText("Create an image" if clear else "Edit an image")
        self.prompt.setPlaceholderText("Describe the image you want…" if clear else "What should change? What should stay the same?")
        for widget in (self.thumb, self.remove):
            widget.setVisible(not clear)
        self.source_sizes()
        self.preset(0)
        self.hint.setVisible(clear)
        self.refresh_models()
        if clear:
            self.display()
        return True

    def source_sizes(self):
        image = self.source
        self.shape.clear()
        if not image.isNull():
            self.thumb.setPixmap(QPixmap.fromImage(image.scaled(78, 52, Qt.AspectRatioMode.KeepAspectRatio,
                                                               Qt.TransformationMode.SmoothTransformation)))
            self.thumb.setToolTip(f"Original: {image.width()} × {image.height()}")
            self.shape.addItem("Auto", image_size(image))
            if min(image.width(), image.height()) >= 256 and max(image.width(), image.height()) <= 2048:
                self.shape.addItem("Original", (image.width(), image.height()))
        for name, size in SIZES.items():
            self.shape.addItem(name, size)
        self.shape.addItem("Custom")

    def open_folder(self, *, folder=None):
        path = folder or self.current or self.store
        try:
            path.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        except OSError as error:
            QMessageBox.warning(self, "Open folder", str(error))

    def generation(self, folder):
        if self.running and self.running.folder == folder:
            return self.running
        return next((run for run in self.pending if run.folder == folder), None)

    def load_history(self):
        self.records = {}
        groups = set()
        for path in sorted(self.store.glob("*/run.json"), reverse=True):
            try:
                if path.is_symlink() or path.parent.resolve() != self.store.resolve() / path.parent.name:
                    continue
                info = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(info, dict) or not isinstance(info.get("prompt"), str):
                    continue
                if isinstance(info.get("group"), str) and info["group"]:
                    groups.add(info["group"])
                self.records[path.parent.name] = (path, info)
            except (OSError, ValueError, RuntimeError):
                continue
        selected = self.groups.currentData()
        self.groups.blockSignals(True)
        self.groups.clear()
        self.groups.addItem("All groups")
        self.groups.addItem("Ungrouped", "")
        for group in sorted(groups, key=str.casefold):
            self.groups.addItem(group, group)
        if selected is not None:
            self.groups.setCurrentIndex(max(0, self.groups.findData(selected)))
        self.groups.blockSignals(False)
        self.filter_history()

    def filter_history(self):
        self.history.clear()
        kind = self.session_type.currentIndex()
        group = self.groups.currentData()
        queued = {run.folder: i for i, run in enumerate(self.pending, 1)}
        for path, info in self.records.values():
            try:
                setup = bool(info.get("name"))
                if kind in (1, 2) and setup != (kind == 2):
                    continue
                if group is not None and info.get("group", "") != group:
                    continue
                if kind == 3 and not info.get("favorites"):
                    continue
                name = info.get("title") or info.get("name") or info.get("setup") or " ".join(info["prompt"].split())
                count = len(info.get("results", {}))
                label = "Saved setup" if setup else f"{count} image" + ("s" if count != 1 else "")
                if self.running and path.parent == self.running.folder:
                    label = "Running"
                elif path.parent in queued:
                    label = f"Queued #{queued[path.parent]}"
                elif path.parent in self.outcomes:
                    label = self.outcomes[path.parent][0] + "  ·  " + label
                label += "  ·  " + info["date"]
                if info.get("filename") and not (setup or info.get("title")):
                    name = info["filename"] + " · " + name
                for key in info.get("models", []):
                    if control := info.get("tuning", {}).get(key, {}).get("control"):
                        name = f"ControlNet {control:g} · {name}"
                        break
                if info.get("favorites"):
                    name = "★ " + name
                if info.get("group"):
                    label = info["group"] + "  ·  " + label
                item = QListWidgetItem(name[:75] + "\n" + label)
                item.setData(Qt.ItemDataRole.UserRole, path)
                models = ", ".join(MODELS[k].name for k in info.get("models", []) if k in MODELS)
                tip = f"{label}\n{models}\n{info['prompt'][:500]}"
                if path.parent in self.outcomes:
                    tip += "\n" + self.outcomes[path.parent][1]
                item.setToolTip(tip)
                self.history.addItem(item)
                if self.current == path.parent:
                    self.history.setCurrentItem(item)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                continue

    def session_menu(self, pos):
        item = self.history.itemAt(pos)
        if not item:
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        _, info = self.records[path.parent.name]
        menu = QMenu(self.history)
        menu.addAction("Open", lambda: self.restore(path))
        menu.addAction("Open folder", lambda: self.open_folder(folder=path.parent))
        menu.addAction("Copy prompt", lambda: QApplication.clipboard().setText(info["prompt"]))
        menu.addSeparator()

        def rename():
            field = "name" if info.get("name") else "title"
            title = info.get(field) or info.get("setup") or " ".join(info["prompt"].split())[:75]
            value, ok = QInputDialog.getText(self, "Rename session", "Name", text=title)
            if ok and value.strip():
                self.change_session(path, field, value.strip())

        def new_group():
            value, ok = QInputDialog.getText(self, "New group", "Group name")
            if ok and value.strip():
                self.change_session(path, "group", value.strip())

        menu.addAction("Rename…", rename)
        move = menu.addMenu("Move to group")
        move.addAction("New group…", new_group)
        move.addSeparator()
        for i in range(1, self.groups.count()):
            group = self.groups.itemData(i)
            action = move.addAction(self.groups.itemText(i).replace("&", "&&"),
                                    lambda _, g=group: self.change_session(path, "group", g))
            action.setCheckable(True)
            action.setChecked(info.get("group", "") == group)
        menu.addSeparator()
        run = self.generation(path.parent)
        if run and run is not self.running:
            menu.addAction("Remove from queue", lambda: self.unqueue(run))
        menu.addAction("Delete from disk…", lambda: self.delete_session(path)).setEnabled(
            not run and path.parent != self.upscaling)
        menu.exec(self.history.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def unqueue(self, run):
        if run in self.pending:
            self.pending.remove(run)
            self.outcomes[run.folder] = ("Cancelled", "Removed from queue")
            self.filter_history()
            self.tick()
            if self.current == run.folder:
                self.display()

    def change_session(self, path, field, value):
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
            info[field] = value
            self.write_info(path, info)
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, "Update session", str(error))
            return
        if run := self.generation(path.parent):
            run.info[field] = value
        if self.current == path.parent:
            self.info[field] = value
            if field == "name":
                self.setup_name = value
        self.load_history()

    def delete_session(self, path):
        folder = path.parent
        if self.generation(folder) or self.upscaling == folder or folder.name not in self.records or folder.parent != self.store:
            return
        if self.anchor and self.anchor[1].parent == folder and folder != self.current:
            QMessageBox.information(self, "Delete session", "This edit needs the session’s ForceEdit data. Start a new session first.")
            return
        _, info = self.records[folder.name]
        title = info.get("name") or info.get("title") or info.get("setup") or info["prompt"][:70]
        count = len(info.get("results", {}))
        outputs = f" and {count} generated image" + ("s" if count != 1 else "") if count else ""
        confirm = QMessageBox(QMessageBox.Icon.Warning, "Delete session from disk?",
                              f"Permanently delete “{title}”{outputs}?",
                              QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, self)
        confirm.setTextFormat(Qt.TextFormat.PlainText)
        confirm.setInformativeText("This also removes upscales, saved inputs, masks and settings in this folder. "
                                   "Original files outside it and other sessions are kept.\n\n" + str(folder))
        confirm.button(QMessageBox.StandardButton.Yes).setText("Delete from disk")
        confirm.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if confirm.exec() != QMessageBox.StandardButton.Yes:
            return
        try:
            if (folder.resolve() != self.store.resolve() / folder.name or path.is_symlink()
                    or not re.fullmatch(r"\d{8}-\d{6}-\d{6}", folder.name)):
                raise ValueError("This is not a local Studio session folder.")
            files = list(folder.iterdir())
            for file in files:
                if not file.is_file() or file.is_symlink() or not re.fullmatch(
                        r"run\.json|input\.safetensors|(?:input|mask|reference-\d+)\.png|"
                        rf"(?:{'|'.join(MODELS)})(?:-\d+)?(?:-base)?(?:-4x\.png|\.png|\.safetensors)", file.name):
                    raise ValueError(f"Move {file.name} out of the session folder before deleting it.")
            for file in files:
                if file != path:
                    file.unlink()
            path.unlink()
            folder.rmdir()
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "Delete session", str(error))
        if not path.exists() and self.current == folder:
            self.reset()
        if self.parent_edit and self.parent_edit[0] == folder.name and not path.exists():
            self.parent_edit = None
            self.back.setEnabled(False)
        self.load_history()

    def previous(self):
        if self.parent_edit:
            self.open_result(*self.parent_edit)

    def open_result(self, folder, name):
        if folder not in self.records:
            QMessageBox.information(self, "Previous edit", "The earlier run folder is missing.")
            return
        path, _ = self.records[folder]
        if self.restore(path) and name in self.pictures:
            self.inspect(name)

    def branches(self):
        dialog = QDialog(self, windowTitle="Edit branches")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Open any result and choose “Edit this image” to start a new branch."))
        tree = QTreeWidget(headerHidden=True, iconSize=QSize(80, 52))
        layout.addWidget(tree)
        nodes = {}
        selected = None
        for folder, (path, info) in sorted(self.records.items()):
            parent = nodes.get(tuple(info.get("parent") or ()), tree)
            for name in info.get("results", {}):
                key, _, run = name.removesuffix("-base").partition("-")
                if key not in MODELS or (run and not run.isdecimal()):
                    continue
                label = MODELS[key].name + (f" · {run}" if run else "")
                if control := info.get("tuning", {}).get(key, {}).get("control"):
                    label += f" · ControlNet {control:g}"
                if name.endswith("-base"):
                    label += " · Base"
                if name in info.get("favorites", []):
                    label = "★ " + label
                node = QTreeWidgetItem(parent, [f"{label} · {info['date']}\n{' '.join(info['prompt'].split())[:85]}"])
                reader = QImageReader(str(path.parent / f"{name}.png"))
                if reader.size().isValid():
                    reader.setScaledSize(reader.size().scaled(tree.iconSize(), Qt.AspectRatioMode.KeepAspectRatio))
                    node.setIcon(0, QIcon(QPixmap.fromImage(reader.read())))
                node.setData(0, Qt.ItemDataRole.UserRole, (folder, name))
                nodes[folder, name] = node
                if path.parent == self.current or self.parent_edit == [folder, name]:
                    selected = node
        tree.expandAll()
        tree.setCurrentItem(selected or next(reversed(nodes.values()), None))
        tree.itemActivated.connect(dialog.accept)
        layout.addLayout(row(None, button("Close", dialog.reject), button("Open result", dialog.accept, "primary")))
        fit_dialog(dialog, 780, 560)
        if dialog.exec() and tree.currentItem():
            self.open_result(*tree.currentItem().data(0, Qt.ItemDataRole.UserRole))
        dialog.deleteLater()

    def presets(self):
        dialog = QDialog(self, windowTitle="Apply a preset")
        layout = QVBoxLayout(dialog)
        options = QListWidget()
        layout.addWidget(options)
        note = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText)
        layout.addWidget(note)
        choices = []
        for name, (amount, prompt) in PRESETS.items():
            if not self.source.isNull():
                options.addItem(name)
                choices.append({"name": name, "prompt": prompt, "amount": amount})
        for _, info in self.records.values():
            if info.get("name"):
                options.addItem("Saved · " + info["name"])
                choices.append(info)
        if not choices:
            QMessageBox.information(self, "Presets", "Add an image for remaster presets, or save a setup first.")
            dialog.deleteLater()
            return

        def explain(index):
            item = choices[index]
            summary = ("Apply prompt, models, canvas, seed and settings to your current input." if "models" in item else
                       f"Apply prompt and {item['amount']}% edit strength to the selected models.")
            note.setText(summary + "\n\n" + item["prompt"][:350])

        options.currentRowChanged.connect(explain)
        options.setCurrentRow(0)
        options.itemActivated.connect(dialog.accept)
        layout.addLayout(row(None, button("Cancel", dialog.reject), button("Apply", dialog.accept, "primary")))
        dialog.resize(480, 420)
        if dialog.exec():
            self.apply_preset(choices[options.currentRow()])
        dialog.deleteLater()

    def apply_preset(self, info):
        if "models" in info:
            if info.get("expand") and not self.mask.isNull():
                QMessageBox.information(self, "Apply a preset", "Clear the painted mask before applying an Extend edges preset.")
                return
            self.expand.setChecked(bool(info.get("expand") and not self.source.isNull()))
            self.tuning = defaults()
            for key, values in info.get("tuning", {}).items():
                if key in MODELS:
                    self.tuning[key] = {k: values[k] for k in
                                        ("negative", "lora", "strength", "compare", "pab", "control") if k in values}
                    self.tuning[key].update(steps=int(values["steps"]), cfg=float(values["cfg"]))
                    if values.get("lora"):
                        self.tuning[key]["strength"] = float(values.get("strength", 1.))
            self.refresh_models()
            self.seed.setText(str(info["seed"]))
            self.runs.setValue(1 if info.get("grid") else info.get("runs", 1))
            if "size" in info:
                self.set_size(*info["size"])
            elif not info["edit"]:
                self.preset(info.get("shape", 0))
            for key, box in self.models.items():
                box.setChecked(box.isEnabled() and key in info["models"] and key != "minimax")
            self.sweep = info.get("grid", []) if len(self.selected()) == 1 else []
            self.negative.setText(info.get("negative", ""))
        if not self.source.isNull():
            if self.expand.isChecked():
                self.before_extension = info.get("amount", 100)
            else:
                self.amount.setValue(info.get("amount", 100))
        self.clear_suggestion()
        self.prompt.setPlainText(info["prompt"])
        self.setup_name = info.get("name") or info.get("setup", "")
        self.update_action()

    def restore(self, item):
        path = item if isinstance(item, Path) else item.data(Qt.ItemDataRole.UserRole)
        try:
            run = self.generation(path.parent)
            info = run.info if run else json.loads(path.read_text(encoding="utf-8"))
            source = read_image(path.parent / "input.png") if info["edit"] else QImage()
            if info["edit"] and source.isNull():
                raise ValueError("The original image is missing.")
            if not self.attach(source, clear=not info["edit"]):
                return False
            if info["edit"]:
                if info.get("mask"):
                    self.mask = read_image(path.parent / "mask.png")
                    if self.mask.isNull():
                        raise ValueError("The saved mask is missing. Restore mask.png before repeating this edit.")
                self.references = [read_image(path.parent / f"reference-{i}.png")
                                   for i in range(info.get("references", 0))]
                if any(im.isNull() for im in self.references):
                    raise ValueError("A saved reference image is missing.")
            if info.get("anchor") and recipe(info["anchor"]) in FORCEEDIT:
                self.anchor = (info["anchor"], path.parent / "input.safetensors")
            self.parent_edit = info.get("parent")
            self.back.setEnabled(bool(self.parent_edit and self.parent_edit[0] in self.records))
            self.filename = info.get("filename", "")
            self.apply_preset(info)
            self.current = path.parent
            self.info = info
            self.display(info.get("results", {}))
            return True
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            QMessageBox.warning(self, "Reopen images", str(error))

    def save_setup(self):
        name, ok = QInputDialog.getText(self, "Save image setup", "Name")
        if ok and name.strip() and self.snapshot(name.strip()):
            self.setup_name = name.strip()

    def snapshot(self, name=""):
        seed = self.seed.text() or ("" if name else secrets.randbelow(2**31))
        info = {"name": name, "setup": self.setup_name,
                "prompt": self.prompt.toPlainText(), "models": self.selected(),
                "size": self.dimensions(), "runs": self.runs.value(), "tuning": deepcopy(self.tuning),
                "seed": seed, "edit": not self.source.isNull(), "results": {}}
        if negative := self.negative.text().strip():
            info["negative"] = negative
        group = self.groups.currentData()
        if group is None:
            origin = self.current.name if self.current else self.parent_edit[0] if self.parent_edit else None
            group = self.records.get(origin, (None, {}))[1].get("group")
        if group:
            info["group"] = group
        if self.sweep:
            info.update(grid=deepcopy(self.sweep), runs=len(self.sweep))
        if self.filename:
            info["filename"] = self.filename
        if self.parent_edit:
            info["parent"] = self.parent_edit
        if info["edit"]:
            info.update(amount=self.amount.value(), expand=self.expand.isChecked(),
                        mask=not self.mask.isNull(), references=len(self.references))
        if (self.anchor and self.anchor[0] in info["models"] and self.tuning[self.anchor[0]].get("pab")
                and self.source.size() == QSize(*info["size"])):
            info["anchor"] = self.anchor[0]
        try:
            folder = self.save_input(info, self.source, self.mask, self.references)
        except OSError as error:
            QMessageBox.warning(self, "Save images", str(error))
            return None
        self.load_history()
        return folder, info

    def save_input(self, info, source, mask, references):
        now = datetime.now()
        folder = self.store / now.strftime("%Y%m%d-%H%M%S-%f")
        info["date"] = now.strftime("%d %b  %H:%M")
        folder.mkdir(parents=True)
        if info["edit"] and not source.save(str(folder / "input.png")):
            raise OSError("Couldn’t save the reference image.")
        if info.get("mask") and not mask.save(str(folder / "mask.png")):
            raise OSError("Couldn’t save the mask.")
        for i, image in enumerate(references):
            if not image.save(str(folder / f"reference-{i}.png")):
                raise OSError("Couldn’t save an extra reference.")
        if info.get("anchor"):
            shutil.copyfile(self.anchor[1], folder / "input.safetensors")
        self.write_info(folder / "run.json", info)
        return folder

    def result_title(self, name, info=None):
        info = self.info if info is None else info
        key, _, run = name.removesuffix("-base").partition("-")
        title = MODELS[key].name
        if name in info.get("favorites", []):
            title = "★ " + title
        if info.get("grid"):
            settings = result_settings(info, name)
            title += f"  ·  {settings['steps']} steps · Guidance {settings['cfg']:g}"
            if settings.get("lora"):
                title += f" · LoRA {settings['strength']:g}×"
            return title
        if info.get("runs", 1) > 1:
            title += f"  ·  Run {run or 1}"
        if name.endswith("-base"):
            title += "  ·  Base"
        elif info.get("tuning", {}).get(key, {}).get("pab"):
            title += "  ·  ForceEdit"
        elif info.get("tuning", {}).get(key, {}).get("lora"):
            title += "  ·  LoRA"
        return title

    @staticmethod
    def write_info(path, info):
        out = QSaveFile(str(path))
        data = json.dumps(info, indent=2).encode()
        if not out.open(QIODevice.OpenModeFlag.WriteOnly) or out.write(data) != len(data) or not out.commit():
            raise OSError(out.errorString())

    def toggle_favorite(self, name):
        favorites = set(self.info.get("favorites", []))
        favorites.symmetric_difference_update([name])
        previous = self.info.get("favorites", [])
        self.info["favorites"] = sorted(favorites)
        try:
            self.write_info(self.current / "run.json", self.info)
        except OSError as error:
            self.info["favorites"] = previous
            QMessageBox.warning(self, "Favorite", str(error))
            return
        self.load_history()
        self.display(self.info["results"])

    def result_seed(self, name):
        result = self.info["results"][name]
        return result["seed"] if isinstance(result, dict) else self.info["seed"]

    def result_details(self, name):
        settings = result_settings(self.info, name)
        release = MODELS[name.partition("-")[0]].release()
        text = f"{release}  ·  Seed {self.result_seed(name)}  ·  {settings['steps']} steps  ·  Guidance {settings['cfg']:g}"
        if settings.get("lora"):
            text += f"  ·  {adapter(settings['lora'])[0]} {settings['strength']:g}×"
            if settings["lora"] in FORCEEDIT.values():
                text += " with protection" if settings.get("pab") else " (LoRA only)"
        if settings.get("control"):
            text += f"  ·  ControlNet {settings['control']:g}"
        if self.info.get("amount", 100) < 100:
            text += f"  ·  Edit {self.info['amount']}%"
        if self.info.get("mask") or self.info.get("expand"):
            text += "  ·  Outpaint" if self.info.get("expand") else "  ·  Masked"
        return text

    def add_result(self, name, result, image):
        view = QWidget()
        col = QVBoxLayout(view)
        col.setContentsMargins(0, 0, 0, 0)
        seconds = result["seconds"] if isinstance(result, dict) else result
        title = self.result_title(name)
        view.setToolTip(self.result_details(name))
        heading = QLabel(title, objectName="runtimeHeading", wordWrap=True)
        timing = QLabel(f"{seconds:.1f} s", objectName="muted")
        if self.info.get("runs", 1) > 1:
            col.setSpacing(2)
            col.addWidget(heading)
            col.addLayout(row(QLabel(f"Seed {self.result_seed(name)}", objectName="muted"), None, timing))
        else:
            col.addLayout(row(heading, None, timing))
        if image.isNull():
            col.addWidget(QLabel("Image missing", objectName="muted"))
        else:
            self.pictures[name] = self.current / f"{name}.png"
            self.tile_ratio = image.width() / image.height()
            if max(image.width(), image.height()) > 960:
                image = image.scaled(960, 960, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            pic = Picture(image)
            pic.setMinimumHeight(150)
            pic.setAccessibleName("View " + title)
            pic.clicked.connect(lambda: self.inspect(name))
            col.addWidget(pic, 1)
        self.tiles[name] = view
        self.preview.setVisible(not self.source.isNull())
        self.grid.addWidget(view, (len(self.tiles) - 1) // self.columns, (len(self.tiles) - 1) % self.columns)
        self.guide.setText("Click a result to compare, copy or edit it.")
        self.guide.show()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "tiles", None):
            self.arrange()

    def arrange(self, *, regroup=False):
        columns = 2 if self.results.width() >= 535 else 1
        if len(self.tiles) == 2 and self.tile_ratio * (self.results.height() - 115) > self.results.width():
            columns = 1
        if columns != self.columns or regroup:
            self.columns = columns
            names = list(self.tiles) if self.running and self.current == self.running.folder else self.ordered(self.tiles)
            for i, name in enumerate(names):
                self.grid.addWidget(self.tiles[name], i // columns, i % columns)

    @staticmethod
    def ordered(names):
        return sorted(names, key=lambda name: int(name.removesuffix("-base").partition("-")[2] or 1))

    def display(self, results=None):
        while self.grid.count():
            self.grid.takeAt(0).widget().deleteLater()
        self.pictures = {}
        self.tiles = {}
        self.arrange()
        self.guide.setVisible(bool(results))
        if results:
            for name, result in results.items():
                key, _, run = name.removesuffix("-base").partition("-")
                if key in MODELS and (not run or run.isdecimal()):
                    self.add_result(name, result, read_image(self.current / f"{name}.png"))
            self.arrange(regroup=True)
        elif not self.source.isNull():
            w, h = self.dimensions()
            pic = Picture(canvas_image(self.source, (w, h), self.expand.isChecked()))
            pic.setAccessibleName("Open original in viewer")
            pic.clicked.connect(lambda: self.inspect(None))
            self.grid.addWidget(pic, 0, 0)
            if self.expand.isChecked():
                label = "Extended canvas"
            elif not self.crop_note.isHidden():
                label = "Center crop"
            else:
                label = "Original" if self.source.size() == QSize(w, h) else "Resized preview"
            action = "View uncropped image" if label == "Center crop" else "Open viewer"
            self.guide.setText(f"{label}  ·  {w} × {h}  ·  {action}")
            self.guide.show()
        else:
            empty = QWidget()
            col = QVBoxLayout(empty)
            col.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if run := self.generation(self.current):
                col.addWidget(QLabel("Generating…" if run is self.running else "Queued", objectName="blanktitle"))
            elif self.install.problem():
                col.addWidget(QLabel("Set up local generation", objectName="blanktitle"))
                col.addWidget(QLabel("Find or install ComfyUI and choose a models folder.", objectName="muted"))
                col.addWidget(button("Image setup…", self.configure, "primary"))
            elif not any(box.isEnabled() for key, box in self.models.items() if key != "minimax"):
                col.addWidget(QLabel("Choose an image model", objectName="blanktitle"))
                col.addWidget(button("Find a model", self.find_model, "primary"))
            else:
                col.addWidget(QLabel("Drop an image here to edit", objectName="blanktitle"))
                col.addWidget(QLabel("Or type a prompt to start from scratch.", objectName="muted"))
                col.addWidget(button("Choose image…", self.choose))
            self.grid.addWidget(empty, 0, 0)

    def inspect(self, key, preview=False):
        dialog = QDialog(self, windowTitle="View image")
        layout = QVBoxLayout(dialog)
        # A batch can advance to another run while this dialog is open.
        pictures = self.pictures.copy() if key else {}
        keys = self.ordered(pictures) if key else [None]
        titles = {name: self.result_title(name) for name in pictures}
        descriptions = {name: self.result_details(name) for name in pictures}
        favorites = self.info.get("favorites", []) if key else []
        editable = bool(key)
        source = self.source
        if preview:
            size = self.dimensions()
            source = canvas_image(source, size, self.expand.isChecked())
        elif key and not source.isNull() and "size" in self.info:
            size = self.info["size"]
            source = canvas_image(source, size, self.info.get("expand", False))
        canvas = Comparison(source)
        title = QLabel(objectName="blanktitle")
        against = QComboBox(accessibleName="Compare against")
        pair = None
        if not source.isNull():
            against.addItem("Original (extended)" if key and self.info.get("expand") else
                            "Original (cropped)" if key and "size" in self.info and
                            tuple(self.info["size"]) != proportional_size(self.source, self.info["size"][0])
                            else "Original", None)
        if key:
            for name in keys:
                against.addItem(titles[name], name)
            pair = key.removesuffix("-base") if key.endswith("-base") else key + "-base"
            if pair in keys:
                against.setCurrentIndex(against.findData(pair))
        mode = QComboBox(accessibleName="Comparison mode")
        mode.addItems(["Side by side", "Slider", "Result"])
        meta = QLabel(objectName="muted")
        upscale = button("Upscale 4×", lambda: dialog.done(3))
        creative = button("Creative upscale…", lambda: dialog.done(4))
        creative.setToolTip("Prepare a larger image and a low-strength detail pass. Review the prompt before generating.")
        creative.setVisible(editable)
        favorite = button("Favorite", lambda: star())
        favorite.setVisible(editable)
        hint = QLabel(objectName="muted")
        layout.addLayout(row(against, None, hint, None, title, meta))
        layout.addWidget(canvas, 1)
        compare = bool(key and against.count() > 1)
        hint.setVisible(compare)
        against.setVisible(compare)
        mode.setVisible(compare)

        def change_reference():
            ref = against.currentData()
            image = read_image(pictures[ref]) if ref else source
            if image.isNull():
                QMessageBox.warning(dialog, "View image", "The comparison image is missing or unreadable.")
                return
            canvas.source = image
            hint.setText("Hold Space for comparison" if ref else "Hold Space for original")
            against.setToolTip(descriptions[ref] if ref else "Reference used for this edit")
            canvas.update()

        def change_mode(value):
            canvas.mode = value
            canvas.update()

        def star():
            nonlocal favorites
            self.toggle_favorite(key)
            favorites = self.info.get("favorites", [])
            titles[key] = self.result_title(key)
            title.setText(titles[key])
            against.setItemText(against.findData(key), titles[key])
            favorite.setText("Unfavorite" if key in favorites else "Favorite")

        def show(index):
            nonlocal key
            previous = key
            key = keys[index % len(keys)]
            title.setText(titles[key] if key else "Canvas preview" if preview else "Original")
            image = read_image(pictures[key]) if key else source
            if image.isNull():
                dialog.reject()
                QMessageBox.warning(self, "View image", "The image is missing or unreadable.")
                return False
            canvas.image = image
            canvas.update()
            meta.setText(f"{image.width()} × {image.height()}")
            if key:
                details.setText(descriptions[key])
            if editable:
                favorite.setText("Unfavorite" if key in favorites else "Favorite")
                creative.setEnabled(max(image.width(), image.height()) < 2048 and not key.startswith("minimax"))
                saved = self.large_path(key).is_file()
                upscale.setText("View 4×" if saved else "Upscale 4×")
                upscale.setEnabled(saved or not self.active)
                upscale.setToolTip(f"Real-ESRGAN · {image.width() * 4} × {image.height() * 4} · Separate PNG in this run’s folder")
            if compare:
                against.model().item(against.findData(previous)).setEnabled(True)
                if against.currentData() == key:
                    against.setCurrentIndex(against.findData(previous) if previous != key else 1)
                against.model().item(against.findData(key)).setEnabled(False)
            return True

        details = QLabel(objectName="muted", wordWrap=True, alignment=Qt.AlignmentFlag.AlignCenter)
        details.setVisible(bool(key))
        layout.addWidget(details)
        if compare:
            mode.currentTextChanged.connect(change_mode)
            if source.isNull() and pair not in keys:
                mode.setCurrentText("Result")
            change_mode(mode.currentText())
            against.currentIndexChanged.connect(change_reference)
            def reveal_reference():
                if mode.currentText() == "Result":
                    mode.setCurrentText("Side by side")

            against.activated.connect(reveal_reference)
        if not show(keys.index(key)):
            dialog.deleteLater()
            return
        if compare:
            change_reference()
        actions = row(mode, button("−", lambda: canvas.magnify(.8)), button("Fit", lambda: canvas.magnify(0)),
                      button("+", lambda: canvas.magnify(1.25)), None)
        if len(keys) > 1:
            for label, delta in (("Left", -1), ("Right", 1)):
                b = button("", lambda _, d=delta: show(keys.index(key) + d))
                b.setIcon(icon(label.lower()))
                QShortcut(label, dialog, activated=b.click)
                b.setAccessibleName(label)
                actions.addWidget(b)
        layout.addLayout(actions)
        actions = row(button("Copy", lambda: QApplication.clipboard().setImage(canvas.image)))

        def save_as():
            path, _ = QFileDialog.getSaveFileName(dialog, "Save image", f"{title.text()}.png", "PNG (*.png)")
            if path and not canvas.image.save(path, "PNG"):
                QMessageBox.warning(dialog, "Save image", "Couldn’t write the image.")
        actions.addWidget(button("Save as…", save_as))
        actions.addWidget(favorite)
        actions.addStretch()
        actions.addWidget(creative)
        actions.addWidget(upscale)
        upscale.setVisible(editable)
        if editable:
            actions.addWidget(button("Edit this image", lambda: dialog.done(2), "primary"))
        actions.addWidget(button("Close", dialog.reject))
        layout.addLayout(actions)
        if compare:
            for widget in [dialog, *dialog.findChildren(QWidget)]:
                widget.installEventFilter(canvas)
        dialog.resize(self.window().size() - QSize(60, 80))
        action = dialog.exec()
        if action == 3:
            self.upscale(key, canvas.image.size())
        elif action in (2, 4):
            model = key.partition("-")[0]
            amount = self.info.get("amount", 100)
            self.tuning = defaults()
            self.tuning[model] = result_settings(self.info, key, editing=True)
            self.negative.setText(self.info.get("negative", ""))
            if action == 4:
                if recipe(model) == "turbo":
                    regular = model.replace("turbo", "qwen")
                    model = regular if not self.install.missing(regular) else "flux"
                self.tuning[model].pop("pab", None)
            anchor = self.pictures[key].with_suffix(".safetensors")
            self.attach(canvas.image)
            self.amount.setValue(amount)
            self.parent_edit = [anchor.parent.name, key]
            self.back.setEnabled(True)
            if self.tuning[model].get("pab"):
                self.anchor = (model, anchor)
            self.set_size(canvas.image.width(), canvas.image.height())
            self.seed.setText(str(self.result_seed(key)))
            self.runs.setValue(1)
            for name, box in self.models.items():
                box.setChecked(name == model and box.isEnabled() and name != "minimax")
            self.prompt.clear()
            if action == 4:
                self.set_size(*proportional_size(canvas.image, min(2048, canvas.image.width() * 2)))
                self.amount.setValue(35)
                self.prompt.setPlainText("Refine fine textures, material detail and clean edges at high resolution. "
                                         "Preserve the composition, shapes, colors, lighting and original style.")
            self.prompt.setFocus()
        dialog.deleteLater()

    def engine_available(self):
        srv = self.host.srv
        if self.host.maintenance_busy() or (srv.get("source") and (srv.get("health") or {}).get("loaded") is not False):
            QMessageBox.information(self, "Images", "Finish the current task and stop the chat model in My models first.")
            return False
        if self.install.problem():
            self.refresh_models()
            self.configure()
            return False
        return True

    def large_path(self, key):
        return self.current / f"{key}-4x.png"

    def upscale(self, key, size):
        path = self.large_path(key)
        if path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
            return
        if self.active or not self.engine_available():
            return
        if not (self.install.models / "upscale_models" / UPSCALER).is_file():
            QMessageBox.information(self, "Upscale 4×",
                                    f"Put {UPSCALER} from Comfy-Org/Real-ESRGAN in {self.install.models / 'upscale_models'}.")
            return
        original = self.pictures[key]
        self.upscaling = self.current
        target = size * 4
        self.state.setText(f"Real-ESRGAN  ·  {target.width()} × {target.height()}")

        def render():
            png, _ = self.engine.upscale(original.read_bytes(), self.cancelled)
            if self.cancelled.is_set():
                raise InterruptedError
            if QImage.fromData(png).size() != target:
                raise OSError("Real-ESRGAN returned an unexpected size.")
            output = QSaveFile(str(path))
            if (not output.open(QIODevice.OpenModeFlag.WriteOnly) or output.write(png) != len(png)
                    or not output.commit()):
                raise OSError(output.errorString())

        def done(error):
            self.upscaling = None
            self.stop_engine_task(error)
            if self.cancelled.is_set() and not path.exists():
                message = "Upscaling cancelled."
            elif error:
                message = f"Upscaling failed: {error}"
            else:
                message = f"Saved {path.name} · {target.width()} × {target.height()}. Open folder to view."
            self.message.setText(message)
            self.message.show()
            self.next_generation()

        def ready(error):
            if error or self.cancelled.is_set():
                done(error)
                return
            self.connect_stream()
            self.background.run(render, done)

        self.start_engine(ready)

    def generate(self):
        for field in (self.wide, self.high, self.runs):
            field.interpretText()
        if not self.go.isEnabled() or not self.engine_available():
            return
        for key in self.selected():
            if self.install.missing(key):
                self.refresh_models()
                self.model_details(key)
                return
        if "minimax" in self.selected() and not self.settings.value("minimaxLicenceAccepted", False, type=bool):
            answer = QMessageBox.question(
                self, "MiniMax H3 Image", "MiniMax restricts where you may use these weights. Check the model licence "
                "for the location of this computer. Are you authorised to run it here?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            self.settings.setValue("minimaxLicenceAccepted", True)
        skipped = []
        if self.batch:
            ready = []
            for path, size in self.batch:
                reason = self.batch_problem(size)
                if reason:
                    skipped.append(f"{Path(path).name}: {reason}")
                else:
                    ready.append((path, size))
            self.batch = ready
            if reason := self.batch_problem(self.source.size()):
                skipped.append(f"{self.filename}: {reason}")
                if not (entry := self.next_input(self.batch, skipped, self.dimensions(), self.expand.isChecked())):
                    self.update_action()
                    self.message.setText("No compatible files left. Check the batch inputs.")
                    self.message.show()
                    return
                self.source, self.filename = entry
                self.current = None
                self.display()
                self.source_sizes()
                self.custom_size()
        saved = self.snapshot()
        if not saved:
            return
        run = Generation(*saved, QImage(self.source), QImage(self.mask),
                         [QImage(image) for image in self.references], self.batch, skipped)
        self.batch = []
        if self.active:
            self.pending.append(run)
            if self.current is None:
                self.current, self.info = saved
                self.display()
            self.update_action()
            self.filter_history()
            self.tick()
            return
        self.current, self.info = saved
        self.follow_batch = bool(run.batch)
        self.start_generation(run)

    def start_generation(self, run):
        self.running = run
        self.file_count = len(run.batch) + 1
        self.batch_saved = 0
        self.prepare_run()
        self.start_engine(self.next_model)

    def next_generation(self):
        if self.pending:
            self.start_generation(self.pending.pop(0))
        else:
            self.finished.emit()

    def prepare_run(self):
        run = self.running
        info = run.info
        self.state.setText("Starting local engine…")
        if info.get("grid"):
            self.queue = [(info["models"][0], i, False) for i in range(len(info["grid"]))]
        else:
            self.queue = list(jobs(info["models"], info["runs"], info["tuning"]))
        self.total = len(self.queue)
        self.reference = None
        self.inputs = {}
        self.area = run.mask
        self.filter_history()
        if self.current == run.folder:
            self.display()

    def next_input(self, batch, skipped, size, expand):
        while batch:
            path, _ = batch.pop(0)
            source = read_image(path)
            if reason := self.batch_problem(source.size(), size, expand):
                skipped.append(f"{Path(path).name}: {reason}")
                continue
            return source, Path(path).name

    def advance_batch(self):
        run = self.running
        previous = run.info
        entry = self.next_input(run.batch, run.skipped, previous["size"], previous["expand"])
        if not entry:
            return
        source, filename = entry
        info = {k: v for k, v in previous.items() if k not in ("favorites", "title", "anchor")}
        info.update(filename=filename, results={})
        folder = self.save_input(info, source, run.mask, run.references)
        self.batch_saved += len(previous["results"])
        if self.follow_batch and self.current == run.folder and not QApplication.activeModalWidget():
            self.current, self.info = folder, info
            self.source, self.filename = source, filename
            self.source_sizes()
            self.custom_size()
            self.follow_batch = True
        run.folder, run.info, run.source = folder, info, source
        self.load_history()
        self.prepare_run()

    def start_engine(self, ready):
        self.errors = []
        self.first_step = None
        self.idle.stop()
        self.cancelled.clear()
        self.set_active(True)
        self.progress_bar.setRange(0, 0)
        self.stage = "Connecting to ComfyUI" if self.port else "Starting ComfyUI"
        self.started = time.monotonic()
        self.tick()
        self.clock.start()
        self.background.run(lambda: self.engine.start(self.install, self.cancelled, self.port), ready)

    def set_active(self, active):
        self.active = active
        self.setup.setEnabled(not active and not self.file_tasks)
        self.activity.setVisible(active)
        self.stop.setVisible(active)
        self.progress_bar.setVisible(active)
        self.stop.setEnabled(active)
        self.unload.setVisible(not active and self.engine.process is not None)
        self.update_action(editing=False)
        self.host.update_buttons()

    def tick(self):
        elapsed = int(time.monotonic() - self.started)
        waiting = f"  ·  {len(self.pending)} queued" if self.pending else ""
        self.activity.setText(f"{self.stage}  ·  {elapsed} s{waiting}")
        self.activity.setToolTip(self.running.info["prompt"] if self.running else "")
        self.stop.setText("Cancel current" if self.pending else "Cancel")

    def progress(self, message):
        event = json.loads(message)
        if not self.active or self.cancelled.is_set():
            return
        data = event["data"]
        if event["type"] == "progress":
            step, total = data["value"], data["max"]
            label = "Tile" if data.get("node") == "upscale" else "Step"
            self.stage = f"{label} {step}/{total}  ·  {step * 100 // max(total, 1)}%"
            if step == 1:
                self.first_step = time.monotonic()
            elif self.first_step and 1 < step < total:
                remaining = (time.monotonic() - self.first_step) * (total - step) / (step - 1)
                self.stage += f"  ·  ~{max(1, round(remaining))} s left"
            self.progress_bar.setRange(0, data["max"])
            self.progress_bar.setValue(data["value"])
        elif event["type"] == "executing":
            phase = {"model": "Loading model", "lora": "Applying LoRA", "clip": "Loading prompt encoder", "text": "Reading prompt",
                     "anchor": "Preparing ForceEdit reference", "commit": "Updating ForceEdit reference",
                     "upscaler": "Loading Real-ESRGAN", "upscale": "Upscaling 4×",
                     "source": "Reading image", "condition": "Reading image", "sample": "Starting render",
                     "decode": "Decoding image", "save": "Saving image"}
            self.stage = phase.get(data.get("node"), self.stage)
        self.tick()

    def connect_stream(self):
        if self.stream is None:
            try:
                from PyQt6.QtWebSockets import QWebSocket
            except ImportError:
                pass
            else:
                self.stream = QWebSocket()
                self.stream.textMessageReceived.connect(self.progress)
                self.stream.open(QUrl(f"ws://127.0.0.1:{self.engine.port}/ws?clientId={self.engine.client}"))

    def next_model(self, error=None):
        run = self.running
        if run.batch and not (self.queue or self.errors or error or self.cancelled.is_set()):
            try:
                self.advance_batch()
            except (OSError, ValueError) as problem:
                error = problem
        if error or self.cancelled.is_set() or not self.queue:
            self.finish(error)
            return
        self.connect_stream()
        info, folder = run.info, run.folder
        key, index, base = self.queue.pop(0)
        name = f"{key}-{index + 1}" if index else key
        if base:
            name += "-base"
        seed = (int(info["seed"]) + (0 if info.get("grid") else index)) % 2**31
        suffix = "  ·  Shared engine" if self.engine.shared else ""
        file = f"File {self.file_count - len(run.batch)}/{self.file_count}  ·  " if self.file_count > 1 else ""
        title = self.result_title(name, info)
        self.state.setText(f"{file}{self.total - len(self.queue)}/{self.total}  ·  {title}{suffix}")
        self.stage = "Waiting for engine" if self.engine.shared else "Preparing"
        self.first_step = None
        self.progress_bar.setRange(0, 0)
        self.started = time.monotonic()
        self.tick()
        width, height = info["size"]
        w, h = engine_size(width, height)

        def render():
            if info["edit"] and self.reference is None:
                source = run.source
                if info.get("expand"):
                    source, self.area = extend(source, width, height, sampling=True)
                    size = run.source.size().scaled(width, height, Qt.AspectRatioMode.KeepAspectRatio)
                    inside = run.source.scaled(*engine_size(size.width(), size.height()),
                                               Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
                    self.inputs["interior"] = self.engine.upload(png(inside))
                scaled = framed(source, width, height)
                self.reference = self.engine.upload(png(scaled))
                if not self.area.isNull():
                    self.inputs["mask"] = self.engine.upload(png(framed(self.area, width, height)))
                if not info.get("expand") and info.get("amount", 100) < 100:
                    self.inputs["denoise"] = info["amount"] / 100
                if run.references:
                    self.inputs["references"] = [self.engine.upload(png(framed(im, width, height))) for im in run.references]
            settings = result_settings(info, name)
            settings.update(self.inputs)
            if settings.pop("pab", False):
                settings["anchor_out"] = folder / f"{name}.safetensors"
                if info.get("anchor") == key:
                    settings["anchor_in"] = folder / "input.safetensors"
            prompt = info["prompt"]
            if info.get("expand"):
                prompt = "Extend this picture seamlessly to fill the whole canvas. Preserve the center. " + prompt
            return self.engine.render(key, prompt, w, h, seed, self.reference, self.cancelled, **settings)

        def done(result):
            if isinstance(result, RuntimeError) and (self.engine.shared or self.engine.process.poll() is None):
                self.errors.append(f"{title}: {result}")
                self.queue = [job for job in self.queue if job[0] != key]
            elif isinstance(result, Exception):
                self.finish(result)
                return
            else:
                png, seconds = result
                try:
                    image = QImage.fromData(png)
                    if image.isNull():
                        raise OSError("ComfyUI returned an unreadable image.")
                    if image.size() != QSize(w, h):
                        raise OSError(f"Expected {w} × {h}, received {image.width()} × {image.height()}.")
                    path = folder / f"{name}.png"
                    if (width, height) != (w, h) or not self.area.isNull():
                        image = trim(image, width, height)
                        if info.get("expand"):
                            source, area = extend(run.source, width, height)
                            image = composite(source, image, area)
                        elif not self.area.isNull():
                            image = composite(canvas_image(run.source, (width, height), False), image, self.area)
                        if not image.save(str(path)):
                            raise OSError("Couldn’t save the cropped image.")
                    else:
                        path.write_bytes(png)
                    record = {"seconds": seconds, "seed": seed}
                    info["results"][name] = record
                    self.write_info(folder / "run.json", info)
                except OSError as save_error:
                    self.finish(save_error)
                    return
                if self.current == folder:
                    if not self.tiles:
                        while self.grid.count():
                            self.grid.takeAt(0).widget().deleteLater()
                    self.add_result(name, record, image)
            self.next_model()

        self.background.run(render, done)

    def stop_engine_task(self, error):
        self.clock.stop()
        stopped = self.cancelled.is_set()
        if self.engine.shared or stopped or error or self.errors:
            self.release()
        else:
            self.idle.start()
            self.state.setText("Local  ·  Ready")
        self.set_active(False)

    def finish(self, error):
        run = self.running
        self.running = None
        self.follow_batch = False
        self.stop_engine_task(error)
        if self.current == run.folder:
            self.arrange(regroup=True)
            if not run.info["results"]:
                self.display()
        count = self.batch_saved + len(run.info["results"])
        seed_label = "First seed" if run.info["runs"] > 1 and not run.info.get("grid") else "Seed"
        message = f"Saved {count}  ·  {seed_label} {run.info['seed']}" if count else ""
        report = self.message if self.current == run.folder and self.go.isEnabled() else self.activity
        report.setToolTip("")
        if self.cancelled.is_set() and (not error or isinstance(error, InterruptedError)):
            message = f"Cancelled. {count} saved."
            self.outcomes[run.folder] = ("Cancelled", message)
        elif error or self.errors:
            if error:
                self.errors.append(str(error))
            message = "\n".join(self.errors)
            self.outcomes[run.folder] = ("Failed", message)
            report.setToolTip(message)
            if len(message) > 200:
                message = message[:200] + "…"
        if run.skipped:
            report.setToolTip("\n".join([message, *run.skipped]))
            message += f"  ·  Skipped {len(run.skipped)} (hover for details)"
        report.setText(message)
        report.show()
        self.load_history()
        self.next_generation()

    def cancel(self, *, all_runs=False):
        if all_runs:
            self.pending.clear()
        self.go.setEnabled(False)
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
