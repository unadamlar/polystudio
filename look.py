"""Shared desktop theme and model list rows."""
import os
from functools import lru_cache
from pathlib import Path

from PyQt6.QtCore import QModelIndex, QRectF, QSettings, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QContextMenuEvent,
    QDrag,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QIcon,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
)

ACCENT = "#ff783e"
GREEN, AMBER, RED, GREY = "#86d9b2", "#efbd70", "#ff8e83", "#a4a7a9"


@lru_cache(maxsize=None)
def icon(name, colour="#c4c6c7"):
    paths = {
        "library": "M3 4h4v16H3z M10 4h3v16h-3z M16 5l3-1 3 15-3 1z",
        "images": "M3 4h18v16H3z M3 17l6-6 4 4 3-3 5 5 M15 8a1 1 0 1 0 2 0a1 1 0 1 0-2 0",
        "create": "M4 4h16v12H9l-5 4z M8 8h8M8 12h5",
        "left": "M15 6l-6 6 6 6",
        "download": "M12 3v12m-5-5 5 5 5-5M3 15v5h18v-5",
        "benchmark": "M3 19a10 10 0 1 1 18 0M12 14l5-6M5 14h1M12 6v1M18 14h1",
        "refresh": "M20 10a8 8 0 1 0-1 7M20 4v6h-6",
        "runtime": "M5 5h14v14H5z M9 9h6v6H9z M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3",
        "commit": "M2 12h5m10 0h5M7 12a5 5 0 1 0 10 0a5 5 0 1 0-10 0",
        "update": "M12 21V8m-5 5 5-5 5 5M4 3h16",
        "remove": "M4 12h16",
        "start": "M6 4v16l13-8z",
        "stop": "M5 5h14v14H5z",
        "chat": "M3 4h18v13H9l-6 4z",
        "connect": "M9 15l6-6m-4-2 2-2a4.25 4.25 0 1 1 6 6l-3 3m-3 3-2 2a4.25 4.25 0 0 1-6-6l3-3",
        "folder": "M2 6V4h7l3 3h10v13H2z M2 10h20",
        "search": "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0zM15 15l6 6",
        "reset": "M4 10a8 8 0 1 1 1 7M4 4v6h6",
        "right": "M9 6l6 6-6 6",
        "down": "M6 9l6 6 6-6",
        "up": "M6 15l6-6 6 6",
    }
    fill = colour if name in ("start", "stop") else "none"
    pix = QPixmap()
    pix.loadFromData(f'<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24">'
                     f'<path d="{paths[name]}" stroke="{colour}" fill="{fill}" stroke-width="1.8" '
                     'stroke-linecap="round" stroke-linejoin="round"/></svg>'.encode())
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def style():
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "polystrata-studio"
    cache.mkdir(parents=True, exist_ok=True)
    for name, fill, x, knob in (("on", ACCENT, 22, "#191a1b"), ("off", "#474a4d", 9, "#c2c5c6")):
        (cache / f"switch-{name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="31" height="18">'
            f'<rect width="31" height="18" rx="9" fill="{fill}"/>'
            f'<circle cx="{x}" cy="9" r="6" fill="{knob}"/></svg>')
    (cache / "arrow.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12">'
                                     '<path d="M2 4l4 4 4-4" fill="none" stroke="#b6b9b9" stroke-width="1.5"/></svg>')
    for direction, points in (("down", "1 1.5 6 6.5 11 1.5"), ("up", "1 6.5 6 1.5 11 6.5")):
        (cache / f"chevron-{direction}.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="8" viewBox="0 0 12 8">'
            f'<path d="M{points}" stroke="#b8b8c4" stroke-width="1.6" fill="none"/></svg>')
    return """
QWidget { background: transparent; color: #edece7; font-size: 10pt; }
QWidget#root, QFrame#center { background: #1b1d1e; }
QFrame#sidebar, QFrame#top { background: #141617; }
QFrame#sidebar { border-right: 1px solid #343638; }
QFrame#top { border-bottom: 1px solid #343638; }
QFrame#panel { background: #202223; }
QFrame#chatComposer { background: #202223; border-top: 1px solid #343638; }
QFrame#chatAttachment { background: #292c2d; border-radius: 5px; }
QFrame#chatUser { background: #2b2e2f; border-radius: 8px; }
QFrame#chatAssistant { background: #202223; border: 1px solid #343738; border-radius: 8px; }
QPlainTextEdit#chatInput { font-size: 10.5pt; padding: 8px; }
QFrame#chatUser QLabel, QFrame#chatAssistant QLabel { background: transparent; }
QFrame#runtimeGroup { background: #222425; border: 1px solid #383b3c; border-radius: 9px; }
QLabel#runtimeHeading { font-size: 11pt; font-weight: 600; color: #cccece; }
QLabel#runtimeName { font-size: 12pt; font-weight: 650; color: #f3f1ea; }
QPushButton#runtimeAction { min-width: 64px; }
QPushButton#runtimeMore { border: none; background: transparent; padding: 1px 5px; font-size: 15pt; color: #bec2c3; }
QPushButton#runtimeMore:hover, QPushButton#runtimeMore:focus { background: #393b3e; }
QPushButton#runtimeMore::menu-indicator { image: none; width: 0; }
QPushButton#modelMore { border: none; background: transparent; padding: 0; min-width: 24px; font-size: 13pt; color: #bec2c3; }
QPushButton#modelMore:hover, QPushButton#modelMore:focus { background: #393b3e; color: white; }
QFrame#runtimeGroup QPushButton#linkbtn { font-size: 10pt; padding: 5px 1px; color: #ffa171; }
QFrame#incoming { background: #232627; border: 1px solid #373b3c; border-radius: 6px; }
QFrame#incoming QPushButton#linkbtn { padding: 2px 3px; margin-left: 23px; color: #ffab80; }
QFrame#rule { background: #37393a; max-height: 1px; min-height: 1px; }
QDialog, QMessageBox, QFileDialog, QMenu { background: #242627; }
QMenu { border: 1px solid #444649; padding: 4px; }
QMenu::item { padding: 7px 14px; }
QMenu::item:selected { background: #3a3d3f; }
QLabel#brand { font-size: 13pt; font-weight: 700; }
QLabel#caption { color: #a4a7a9; font-size: 9pt; font-weight: 650; }
QLabel#blanktitle { font-size: 13pt; font-weight: 650; color: #edece7; }
QLabel#title { font-size: 17pt; font-weight: 650; color: #faf8f2; }
QLabel#muted, QLabel#help, QLabel#flag, QLabel#file { color: #aeb1b2; }
QLabel#flag, QLabel#file, QLabel#meter { font-family: "MONO"; font-size: 8.5pt; }
QLabel#meter { color: #d3d5d3; }
QLabel#modelTitle { font-size: 15pt; font-weight: 650; color: #faf8f2; }
QLabel#updateNote { color: #aeb1b2; font-size: 9pt; }
QLabel#rec { color: GREEN; }
QLabel#badge { color: #ed996e; font-size: 8.5pt; padding-right: 10px; }
QLabel#chip { background: #8c9093; border-radius: 4px; }
QLabel#chip[state="ready"] { background: GREEN; }
QLabel#chip[state="busy"] { background: ACCENT; }
QLabel#chip[state="loading"] { background: AMBER; }
QLabel#chip[state="failed"] { background: RED; }
QLabel#rowtitle[changed="true"] { color: #ffab80; }
QFrame#row:hover { background: #292c2d; }
QFrame#row[changed="true"] { background: #302924; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
    background: #17191a; border: 1px solid #393c3e; border-radius: 4px; padding: 5px 8px;
    selection-background-color: #88432a; selection-color: white; }
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: #56595b; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus { border-color: ACCENT; }
QComboBox { padding-right: 26px; }
QComboBox#canvasPreset { padding-right: 1px; }
QComboBox::drop-down { border: none; width: 26px; }
QComboBox::down-arrow { image: url("ASSETS/arrow.svg"); }
QWidget#benchmark QComboBox::drop-down { width: 28px; }
QWidget#benchmark QComboBox::down-arrow, QComboBox#profile::down-arrow { image: url("ASSETS/chevron-down.svg"); width: 12px; height: 8px; }
QWidget#benchmark QSpinBox::up-button, QWidget#benchmark QSpinBox::down-button { width: 26px; border: none; }
QWidget#benchmark QSpinBox::up-arrow { image: url("ASSETS/chevron-up.svg"); width: 10px; height: 6px; }
QWidget#benchmark QSpinBox::down-arrow { image: url("ASSETS/chevron-down.svg"); width: 10px; height: 6px; }
QAbstractSpinBox#imageSetting::up-button, QAbstractSpinBox#imageSetting::down-button { width: 19px; border: none; }
QAbstractSpinBox#imageSetting::up-arrow { image: url("ASSETS/chevron-up.svg"); width: 10px; height: 6px; }
QAbstractSpinBox#imageSetting::down-arrow { image: url("ASSETS/chevron-down.svg"); width: 10px; height: 6px; }
QWidget#benchmark QComboBox, QWidget#benchmark QSpinBox { min-height: 23px; padding-left: 10px; }
QPushButton#contextMode { border-radius: 0; border: 1px solid #414445; color: #c0c3c4; }
QPushButton#contextMode[edge="first"] { border-top-left-radius: 8px; border-bottom-left-radius: 8px; }
QPushButton#contextMode[edge="last"] { border-top-right-radius: 8px; border-bottom-right-radius: 8px; }
QPushButton#contextMode:checked { background: #493126; border-color: ACCENT; color: white; font-weight: 600; }
QComboBox QAbstractItemView { background: #242627; border: 1px solid #515455; selection-background-color: #73402b; }
QPlainTextEdit { font-size: 9pt; background: #141617; padding: 10px; }
QPlainTextEdit#imagePrompt { font-size: 11pt; }
QScrollArea#imageResults, QPushButton#picture { background: #141617; border: 1px solid #141617; }
QPushButton#picture:hover, QPushButton#picture:focus { border-color: ACCENT; }
QListWidget#imageHistory::item { padding: 9px; color: #c4c6c7; }
QListWidget#imageHistory::item:hover { background: #252728; }
QListWidget#imageHistory::item:selected { background: #392b25; color: #ffab80; }
QTextBrowser { background: #17191a; border: 1px solid #393c3e; selection-background-color: #88432a; }
QTextBrowser#readme { background: transparent; border: none; }
QListWidget { padding: 0; border: none; outline: none; }
QPushButton { background: #303234; border: 1px solid #414445; border-radius: 5px; padding: 7px 14px; }
QPushButton:hover { background: #3e4142; border-color: #55595b; }
QPushButton:pressed { background: #242729; }
QPushButton:disabled { color: #818487; background: #252728; border-color: #323435; }
QPushButton#primary { border-color: ACCENT; color: #17191a; font-weight: 700; background: ACCENT; }
QPushButton#primary:hover { background: #ff955d; }
QPushButton#primary:pressed { background: #eb652a; }
QPushButton#primary:disabled { background: #463229; border-color: #51382c; color: #bc907a; }
QPushButton#flat, QPushButton#nav { background: transparent; border: none; text-align: left;
    padding: 9px 10px; color: #c0c3c4; }
QPushButton#flat:hover, QPushButton#nav:hover { background: #252728; color: white; }
QPushButton#flat:disabled { color: #747779; }
QPushButton#nav { font-weight: 600; }
QPushButton#nav:checked { background: #303234; color: #ffab80; }
QPushButton#studioVersion { text-align: left; padding: 6px 10px; font-size: 9pt; border: none;
    background: transparent; color: #a4a7a9; }
QPushButton#studioVersion:hover, QPushButton#studioVersion:focus { background: #252728; color: white; }
QPushButton#family { text-align: left; padding: 0 5px; background: transparent; border: none;
    color: #a4a7a9; font-size: 8pt; font-weight: 700; }
QPushButton#family:hover { background: #27292a; color: white; }
QPushButton#family:focus { outline: 1px dotted #a4a7a9; outline-offset: -1px; }
QPushButton#small { padding: 4px 9px; font-size: 9pt; }
QPushButton#userec { background: transparent; border: none; color: GREEN; padding: 2px 0; font-size: 8.5pt; }
QPushButton#userec:hover { background: #294239; }
QPushButton#linkbtn { background: transparent; border: none; color: #ff9a68; padding: 5px 6px; font-size: 9pt; }
QPushButton#linkbtn:hover, QPushButton#linkbtn:checked { background: #422f25; }
QToolButton { background: transparent; border: none; color: #a4a7a9; }
QToolButton:hover { color: white; }
QToolButton#info, QToolButton#reset { padding: 3px; border-radius: 3px; }
QToolButton#info:hover, QToolButton#reset:hover, QToolButton#info:focus, QToolButton#reset:focus { background: #464849; }
QToolButton#section { color: #f3f1ec; font-weight: 650; font-size: 10.5pt; padding: 6px 0; }
QPushButton:focus { border-color: ACCENT; }
QToolButton:focus, QPushButton#flat:focus, QPushButton#nav:focus { color: #ffab80; }
QPushButton#filter { font-size: 9pt; margin: 4px; padding: 3px 9px;
    background: #2b2d2e; border-color: #3b3e40; color: #c6c8c9; }
QPushButton#filter:hover { background: #383b3d; border-color: #55595b; color: white; }
QPushButton#filter:checked { background: #493126; border-color: #855035; color: #ffab80; }
QPushButton#filter:checked:hover { background: #5a3929; border-color: #b66b45; }
QPushButton#filter:focus { border-color: ACCENT; }
QFrame#filterDivider { background: #494c4e; }
QCheckBox { spacing: 7px; }
QCheckBox::indicator { width: 31px; height: 18px; }
QCheckBox::indicator:unchecked { image: url("ASSETS/switch-off.svg"); }
QCheckBox::indicator:checked { image: url("ASSETS/switch-on.svg"); }
QCheckBox#imageModel:disabled { color: #b7babc; }
QCheckBox#imageModel::indicator:disabled { image: none; width: 0; }
QSlider::groove:horizontal { height: 3px; background: #45494a; }
QSlider::sub-page:horizontal { background: ACCENT; }
QSlider::handle:horizontal { background: #eeece6; width: 14px; margin: -6px 0; border-radius: 7px; }
QProgressBar { background: #393c3e; border: none; }
QProgressBar::chunk { background: ACCENT; }
QProgressBar#meter::chunk { width: 4px; margin-right: 2px; background: #ff915c; }
QTabWidget::pane { border: none; }
QTabBar::tab { background: transparent; color: #a4a7a9; padding: 9px 12px; border: none; }
QTabBar::tab:selected { color: #f4f2ee; border-bottom: 2px solid ACCENT; }
QTabBar::tab:hover:!selected { color: white; }
QFrame#problem, QLabel#problemtext { background: #412424; border-left: 3px solid RED; padding: 9px; }
QFrame#restartbox { background: #382f22; border-left: 3px solid AMBER; }
QTreeWidget { background: #17191a; border: 1px solid #343638; outline: none; }
QTreeWidget::item { padding: 4px 5px; border: none; }
QTreeWidget::item:hover { background: #27292a; }
QTreeWidget::item:selected { background: #493126; color: white; }
QHeaderView::section { background: #252728; color: #c0c3c4; border: none; border-bottom: 1px solid #37393a;
    padding: 7px 8px; font-size: 9pt; font-weight: 600; }
QScrollArea { border: none; background: transparent; }
QLabel#whyText { color: #d3d1cb; padding: 6px 10px; font-size: 9pt; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle { background: #505456; border-radius: 3px; min-height: 30px; min-width: 30px; }
QScrollBar::handle:hover { background: #727679; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { height: 0; width: 0; background: none; }
QSplitter::handle:horizontal { background: #383a3c; width: 1px; margin: 0 1px; }
QSplitter#logsplit::handle { background: #1b1d1e; }
QSplitter::handle:hover { background: ACCENT; }
QToolTip { background: #2c2e30; color: #eeece7; border: 1px solid #595c5e; padding: 7px; }
""".replace("ACCENT", ACCENT).replace("GREEN", GREEN).replace("AMBER", AMBER).replace("RED", RED) \
        .replace("MONO", QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()) \
        .replace("ASSETS", cache.as_posix())


def runtime_badge(name):
    fg, bg, path = {
        "llama.cpp": ("#9bd4c8", "#243c38", "M10 19v-7l-4-4V3l4 4 4-4v7l4 3v6M6 13h8M6 13v6M6 16h12"),
        "PolyStrata": ("#ffa16f", "#432f26", "M3 8l9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5"),
        "Strata": ("#bcaaf3", "#332e43", "M4 5h16v14H4zM7 9l3 3-3 3M13 15h4"),
    }[name]
    pix = QPixmap()
    pix.loadFromData(f'<svg xmlns="http://www.w3.org/2000/svg" width="88" height="88" viewBox="0 0 40 40">'
                     f'<rect width="40" height="40" rx="9" fill="{bg}"/>'
                     f'<path transform="translate(8 8)" d="{path}" stroke="{fg}" stroke-width="1.7" '
                     'stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>'.encode())
    pix.setDevicePixelRatio(2)
    badge = QLabel()
    badge.setPixmap(pix)
    return badge


class RuntimeRow(QFrame):
    def __init__(self, name, check, action, *, changes=None, target=None, progress=None):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.divider = QFrame(objectName="rule")
        layout.addWidget(self.divider)
        content = QVBoxLayout()
        content.setContentsMargins(20, 21, 16, 21)
        content.setSpacing(16)
        layout.addLayout(content)
        line = QHBoxLayout()
        line.setSpacing(16)
        line.addWidget(runtime_badge(name))
        desc = QVBoxLayout()
        desc.setSpacing(6)
        desc.addWidget(QLabel(name, objectName="runtimeName"))
        self.status = QLabel("Checking…", objectName="muted", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        desc.addWidget(self.status)
        if target is not None:
            desc.addWidget(target, 0, Qt.AlignmentFlag.AlignLeft)
        line.addLayout(desc, 1)
        if changes:
            changes.button.setAccessibleName(f"Show or hide {name} changes")
            line.addWidget(changes.button)
        self.retry = QPushButton("Retry check", objectName="primary", accessibleName=f"Retry {name} update check")
        self.retry.clicked.connect(check)
        self.retry.hide()
        line.addWidget(self.retry)
        line.addWidget(action)
        self.more = QPushButton("⋯", objectName="runtimeMore", accessibleName=f"More options for {name}",
                                cursor=Qt.CursorShape.PointingHandCursor)
        self.more.setFixedSize(30, 32)
        self.menu = QMenu(self.more)
        self.more.setMenu(self.menu)
        line.addWidget(self.more)
        content.addLayout(line)

        details = QFrame()
        info = QVBoxLayout(details)
        info.setContentsMargins(60, 0, 4, 0)
        self.versions = QLabel(objectName="muted", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.path = QLabel(objectName="file", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        for label in (self.versions, self.path):
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            info.addWidget(label)
        content.addWidget(details)
        details.hide()
        toggle = self.menu.addAction("Installation details")
        toggle.setCheckable(True)
        toggle.toggled.connect(details.setVisible)
        self.menu.addSeparator()
        for extra in (changes, progress):
            if extra is not None:
                content.addWidget(extra)


class RuntimeChanges(QFrame):
    def __init__(self, kind):
        super().__init__(objectName="incoming")
        self.kind = kind
        self.button = QPushButton("See changes", objectName="linkbtn", checkable=True,
                                  cursor=Qt.CursorShape.PointingHandCursor)
        self.button.toggled.connect(self.toggle)
        self.button.hide()
        self.stack = QVBoxLayout(self)
        self.stack.setContentsMargins(12, 9, 12, 9)
        self.stack.setSpacing(9)
        self.more = QPushButton(objectName="linkbtn", cursor=Qt.CursorShape.PointingHandCursor)
        self.more.clicked.connect(self.append_rows)
        self.stack.addWidget(self.more, 0, Qt.AlignmentFlag.AlignLeft)
        self.hide()

    def set_changes(self, changes):
        self.changes = changes
        self.button.setVisible(bool(changes))
        if not changes:
            self.button.setChecked(False)
        while self.stack.count() > 1:
            row = self.stack.takeAt(0).widget()
            row.hide()
            row.deleteLater()
        self.shown = 0
        if self.button.isChecked():
            self.append_rows()

    def toggle(self, opened):
        self.button.setText("Hide changes" if opened else "See changes")
        if opened and not self.shown:
            self.append_rows()
        self.setVisible(opened)

    def append_rows(self):
        for ref, subject in self.changes[self.shown:self.shown + 50]:
            line = QFrame()
            row = QHBoxLayout(line)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(10)
            mark = QLabel()
            mark.setPixmap(icon("commit").pixmap(16, 16))
            row.addWidget(mark)
            title = QLabel(subject, wordWrap=True, textFormat=Qt.TextFormat.PlainText)
            title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            row.addWidget(title, 1)
            row.addWidget(QLabel(ref, objectName="file"))
            self.stack.insertWidget(self.shown, line)
            self.shown += 1
        n = min(50, len(self.changes) - self.shown)
        self.more.setVisible(n > 0)
        self.more.setText(f"Show {n} more {self.kind}{'s' if n != 1 else ''}")


class ModelList(QStyledItemDelegate):
    SUB, CHIPS, SECTION = Qt.ItemDataRole.UserRole + 11, Qt.ItemDataRole.UserRole + 12, Qt.ItemDataRole.UserRole + 13

    def __init__(self, view):
        super().__init__(view)
        view.setResizeMode(view.ResizeMode.Adjust)
        view.setVerticalScrollMode(view.ScrollMode.ScrollPerPixel)

    def title(self, option, index):
        font = QFont(option.font)
        font.setWeight(QFont.Weight.DemiBold)
        # Measure before and after the scrollbar appears with the same available width.
        view = self.parent()
        width = max(1, view.width() - view.verticalScrollBar().sizeHint().width() - 26)
        bounds = QFontMetrics(font).boundingRect(index.data() or "")
        return font, QRectF(13, 5, width, bounds.height())

    def sizeHint(self, option, index):
        if index.data(self.SECTION):
            return QSize(1, 24)
        _, rect = self.title(option, index)
        return QSize(1, int(rect.bottom()) + 5)

    def paint(self, p, option, index):
        if index.data(self.SECTION):
            return
        p.save()
        p.translate(option.rect.topLeft())
        r = QRectF(0, 0, option.rect.width(), option.rect.height())
        small = QFont(option.font)
        small.setPointSizeF(8.5)
        selected = option.state & QStyle.StateFlag.State_Selected
        if selected:
            p.fillRect(r, QColor("#372a23"))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            p.fillRect(r, QColor("#27292a"))
        font, rect = self.title(option, index)
        sfm = QFontMetrics(small)
        bold = QFont(small)
        bold.setBold(True)
        bfm = QFontMetrics(bold)
        left, right = 13.0, option.rect.width() - 13.0
        sub = index.data(self.SUB) or ""
        chips = index.data(self.CHIPS) or []
        chips_w = sum(bfm.horizontalAdvance(t) for t, _ in chips) + 10 * max(0, len(chips) - 1)
        sub_w = sfm.horizontalAdvance(sub) if sub else 0.0
        # Keep room for the name; drop the size before squeezing the name too far.
        sub_x = right - chips_w - (10 if chips else 0) - sub_w
        if sub and sub_x < left + 70:
            sub, sub_w, sub_x = "", 0.0, right - chips_w - (10 if chips else 0)
        title_right = (sub_x if sub else right - chips_w) - 8
        p.setFont(font)
        p.setPen(QColor("#ffac82" if selected else "#e8e8e5"))
        name = QFontMetrics(font).elidedText(index.data() or "", Qt.TextElideMode.ElideRight,
                                             max(1, int(title_right - rect.left())))
        p.drawText(QRectF(rect.left(), 0, max(1, title_right - rect.left()), r.height()),
                   Qt.AlignmentFlag.AlignVCenter, name)
        p.setFont(small)
        if sub:
            p.setPen(QColor("#afb1b2"))
            p.drawText(QRectF(sub_x, 0, sub_w, r.height()), Qt.AlignmentFlag.AlignVCenter, sub)
        p.setFont(bold)
        x = right - chips_w
        for text, colour in chips:
            p.setPen(QColor(colour))
            w = bfm.horizontalAdvance(text)
            p.drawText(QRectF(x, 0, w, r.height()), Qt.AlignmentFlag.AlignVCenter, text)
            x += w + 10
        p.restore()


class FamilyButton(QPushButton):
    dragged = pyqtSignal()

    def mousePressEvent(self, event):
        self.origin = event.pos()
        super().mousePressEvent(event)
        event.accept()  # The list would focus the heading on right and middle clicks.

    def mouseMoveEvent(self, event):
        if not event.buttons():
            super().mouseMoveEvent(event)
            event.accept()  # Don't let the list focus the button on mouse movement.
        elif self.isDown() and (event.pos() - self.origin).manhattanLength() >= QApplication.startDragDistance():
            self.setDown(False)
            self.dragged.emit()


class InstalledModels(QListWidget):
    menu_requested = pyqtSignal(object, object)

    def __init__(self):
        super().__init__()
        self.setItemDelegate(ModelList(self))
        self.setMouseTracking(True)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_Hover)  # Track moves over family buttons too.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setDragDropMode(self.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setDropIndicatorShown(False)
        self.outline = QFrame(self.viewport())
        self.outline.setStyleSheet(f"border: 1px solid {ACCENT}; background: rgba(255, 120, 62, 18)")
        self.line = QFrame(self.viewport())
        self.line.setStyleSheet(f"background: {ACCENT}")
        self.clear_preview()
        self.drag_source = None
        self.grouped = False
        self.settings = QSettings("polystrata", "manager")
        self.collapsed = set(self.settings.value("collapsedFamilies", [], type=list))

    def cards(self):
        for i in range(self.count()):
            item = self.item(i)
            if item.paths:
                yield item

    def add_family(self, family, items):
        first = self.count()
        for item in items:
            self.addItem(item)
        if not self.grouped:
            return

        head = QListWidgetItem()
        head.family, head.paths = family, ()
        head.setFlags(Qt.ItemFlag.NoItemFlags)
        head.setData(ModelList.SECTION, True)
        self.insertItem(first, head)
        button = FamilyButton((family or "Other models").replace("&", "&&"), objectName="family", checkable=True,
                              focusPolicy=Qt.FocusPolicy.TabFocus,
                              cursor=Qt.CursorShape.PointingHandCursor, toolTip="Click to expand or collapse. Drag to reorder families.")
        button.dragged.connect(lambda: self.drag_item(head))
        self.setItemWidget(head, button)

        def expand(opened):
            button.setIcon(icon("down" if opened else "right"))
            if opened:
                self.collapsed.discard(family)
            else:
                self.collapsed.add(family)
            for item in items:
                item.setHidden(not opened)

        button.setChecked(family not in self.collapsed)
        button.toggled.connect(expand)
        button.toggled.connect(lambda: self.settings.setValue("collapsedFamilies", sorted(self.collapsed)))
        expand(button.isChecked())

    def clear_preview(self):
        self.line.hide()
        self.outline.hide()
        self.pending_move = None

    def contextMenuEvent(self, event):
        item = self.itemAt(event.pos())
        keyboard = event.reason() == QContextMenuEvent.Reason.Keyboard
        if item is None and keyboard:
            item = self.currentItem()
        if not item or not item.paths:
            event.ignore()
            return
        if self.currentItem() is not item:
            self.setCurrentItem(item)
        if keyboard:
            pos = self.viewport().mapToGlobal(self.visualItemRect(item).center())
        else:
            pos = event.globalPos()
        self.menu_requested.emit(item, pos)
        event.accept()

    def startDrag(self, actions):
        self.drag_item(self.currentItem())

    def drag_item(self, item):
        # Let moveRows do the entire move without Qt removing the dragged row afterwards.
        self.drag_source = item
        drag = QDrag(self)
        drag.setMimeData(self.mimeData([item]))
        drag.exec(Qt.DropAction.MoveAction)
        self.drag_source = None
        self.clear_preview()

    def drop_target(self, pos):
        source = self.drag_source
        target = self.itemAt(pos) or self.item(self.count() - 1)
        if not self.grouped or (source.paths and source.family == target.family):
            after = not target.paths or pos.y() > self.visualItemRect(target).center().y()
            return self.row(source), 1, self.row(target) + after

        # Cross-family moves include the heading and any hidden rows.
        families = [self.item(i).family for i in range(self.count())]
        dest = families.index(target.family)
        if self.row(source) < dest:
            dest += families.count(target.family)
        return families.index(source.family), families.count(source.family), dest

    def dragMoveEvent(self, event):
        super().dragMoveEvent(event)
        if not event.isAccepted() or not self.drag_source:
            self.clear_preview()
            return
        start, count, dest = self.drop_target(event.position().toPoint())
        if start <= dest <= start + count:
            self.clear_preview()
            return
        self.pending_move = start, count, dest
        if count > 1:
            first = self.visualItemRect(self.item(start))
            last = self.visualItemRect(self.item(start + count - 1))
            self.outline.setGeometry(first.united(last))
            self.outline.raise_()
        self.outline.setVisible(count > 1)
        if dest < self.count():
            y = self.visualItemRect(self.item(dest)).top()
        else:
            last = next(self.item(i) for i in reversed(range(self.count())) if not self.item(i).isHidden())
            y = self.visualItemRect(last).bottom() + 1
        inset = 25 if self.grouped and count == 1 else 0
        self.line.setGeometry(inset, max(0, y - 1), self.viewport().width() - inset, 2)
        self.line.raise_()
        self.line.show()

    def dragLeaveEvent(self, event):
        self.clear_preview()
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        if self.pending_move:
            start, count, dest = self.pending_move
            self.model().moveRows(QModelIndex(), start, count, QModelIndex(), dest)
            event.acceptProposedAction()
