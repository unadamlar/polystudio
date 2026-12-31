"""Canvas operations and mask painting in output pixel coordinates."""
from pathlib import Path

from PyQt6.QtCore import (
    QBuffer,
    QIODevice,
    QPointF,
    QProcess,
    QProcessEnvironment,
    QRect,
    QSize,
    Qt,
)
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QShortcut
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


def fit_dialog(dialog, width, height):
    available = dialog.parentWidget().screen().availableSize() - QSize(24, 56)
    if height > available.height():
        dialog.layout().setSpacing(4)
    dialog.resize(QSize(width, height).boundedTo(available))


def png(image):
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, "PNG"):
        raise OSError("Couldn’t prepare the input image.")
    return bytes(buffer.data())


def blank(size):
    mask = QImage(size, QImage.Format.Format_RGB32)
    mask.fill(Qt.GlobalColor.black)
    return mask


def extend(source, width, height, *, sampling=False):
    """Keep the original centered and let the sampler fill the surrounding space."""
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.white)
    rect = QRect(0, 0, width, height)
    size = source.size().scaled(rect.size(), Qt.AspectRatioMode.KeepAspectRatio)
    rect.setSize(size)
    rect.moveCenter(image.rect().center())
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.drawImage(rect, source)
    painter.end()
    mask = blank(image.size())
    mask.fill(Qt.GlobalColor.white)
    if sampling:
        # A thin strip can disappear when the sampler downsizes the mask.
        dx = 16 if 0 < width - size.width() < 32 else 0
        dy = 16 if 0 < height - size.height() < 32 else 0
        rect.adjust(dx, dy, -dx, -dy)
    painter = QPainter(mask)
    painter.fillRect(rect, Qt.GlobalColor.black)
    painter.end()
    return image, mask


def composite(source, result, mask):
    layer = result.convertToFormat(QImage.Format.Format_ARGB32)
    layer.setAlphaChannel(mask.convertToFormat(QImage.Format.Format_Grayscale8))
    output = source.copy()
    painter = QPainter(output)
    painter.drawImage(0, 0, layer)
    painter.end()
    return output


class Canvas(QWidget):
    def __init__(self, image, mask):
        super().__init__(mouseTracking=True, cursor=Qt.CursorShape.CrossCursor)
        self.image = image
        self.mask = QImage(mask) if not mask.isNull() else blank(image.size())
        self.undo = []
        self.point = self.last = None
        self.diameter = 42
        self.mode = "Paint"
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Mask canvas")
        self.setAccessibleDescription("Move with the arrow keys. Hold Shift to move faster. Press Space to apply the tool.")
        self.setMinimumSize(420, 230)

    def frame(self):
        rect = self.image.rect()
        rect.setSize(rect.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio))
        rect.moveCenter(self.rect().center())
        return rect

    def paintEvent(self, event):
        rect = self.frame()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(rect, self.image)
        tint = QImage(self.mask.size(), QImage.Format.Format_ARGB32)
        tint.fill(QColor("#ff5275"))
        tint.setAlphaChannel(self.mask.convertToFormat(QImage.Format.Format_Grayscale8))
        p.setOpacity(.48)
        p.drawImage(rect, tint)
        if self.point is not None and self.image.rect().toRectF().contains(self.point):
            p.setOpacity(1.)
            center = QPointF(rect.x() + self.point.x() * rect.width() / self.image.width(),
                             rect.y() + self.point.y() * rect.height() / self.image.height())
            radius = self.diameter * rect.width() / self.mask.width() / 2 if self.mode in ("Paint", "Erase") else 6
            for color, width in ((Qt.GlobalColor.black, 3), (Qt.GlobalColor.white, 1)):
                p.setPen(QPen(color, width))
                p.drawEllipse(center, radius, radius)
        if self.hasFocus():
            p.setOpacity(1.)
            p.setPen(QPen(QColor("#ff955d"), 2))
            p.drawRect(rect.adjusted(1, 1, -1, -1))

    def pixel(self, pos):
        r = self.frame()
        return QPointF((pos.x() - r.x()) * self.image.width() / r.width(),
                       (pos.y() - r.y()) * self.image.height() / r.height())

    def remember(self):
        self.undo = [*self.undo[-9:], QImage(self.mask)]

    def stroke(self, point):
        color = Qt.GlobalColor.white if self.mode == "Paint" else Qt.GlobalColor.black
        p = QPainter(self.mask)
        p.setPen(QPen(color, self.diameter, cap=Qt.PenCapStyle.RoundCap))
        if self.last == point:
            p.drawPoint(point)
        else:
            p.drawLine(self.last, point)
        p.end()
        self.last = point
        self.update()

    def apply_point(self, point):
        if self.mode in ("Paint", "Erase"):
            self.remember()
            self.last = point
            self.stroke(point)
        else:
            self.window().select(point)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if self.point is None or not self.image.rect().toRectF().contains(self.point):
            self.point = self.image.rect().center().toPointF()
        self.update()

    def keyPressEvent(self, event):
        key = event.key()
        arrows = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
                  Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if key not in arrows and key != Qt.Key.Key_Space:
            return super().keyPressEvent(event)
        point = self.point if self.point is not None else self.image.rect().center().toPointF()
        dx, dy = arrows.get(key, (0, 0))
        step = 10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        x = min(self.image.width() - 1, max(0, int(point.x()) + dx * step))
        y = min(self.image.height() - 1, max(0, int(point.y()) + dy * step))
        self.point = QPointF(x + .5, y + .5)
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.apply_point(self.point)
            self.last = None
        self.update()

    def mousePressEvent(self, event):
        if self.frame().contains(event.pos()):
            self.point = self.pixel(event.position())
            self.apply_point(self.point)

    def mouseMoveEvent(self, event):
        self.point = self.pixel(event.position())
        if self.last is not None:
            self.stroke(self.point)
        self.update()

    def mouseReleaseEvent(self, event):
        self.last = None


class MaskDialog(QDialog):
    def __init__(self, page, image, mask):
        super().__init__(page, windowTitle="Paint mask")
        self.install = page.install
        self.canvas = Canvas(image, mask)
        self.process = None
        layout = QVBoxLayout(self)
        tools = QHBoxLayout()
        self.mode = QComboBox(accessibleName="Selection tool")
        self.mode.addItems(["Paint", "Erase", "Select object", "Select similar color"])
        self.mode.currentTextChanged.connect(self.change)
        self.size_slider = QSlider(Qt.Orientation.Horizontal, accessibleName="Brush diameter")
        self.size_slider.setRange(1, 256)
        self.size_slider.setValue(self.canvas.diameter)
        self.size_slider.valueChanged.connect(lambda value: setattr(self.canvas, "diameter", value))
        tools.addWidget(self.mode)
        tools.addWidget(QLabel("Brush size"))
        tools.addWidget(self.size_slider)
        for action in ("Undo", "Invert", "Clear"):
            tools.addWidget(QPushButton(action, clicked=lambda _, a=action: self.modify(a)))
        QShortcut("Ctrl+Z", self, activated=lambda: self.modify("Undo"))
        layout.addLayout(tools)
        layout.addWidget(self.canvas, 1)
        self.note = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        layout.addWidget(self.note)
        actions = QHBoxLayout()
        self.get_model = QPushButton("SlimSAM files…", clicked=lambda: page.model_details("segment"))
        actions.addWidget(self.get_model)
        actions.addStretch()
        actions.addWidget(QPushButton("Cancel", clicked=self.reject))
        actions.addWidget(QPushButton("Apply mask", objectName="primary", clicked=self.accept))
        layout.addLayout(actions)
        self.change("Paint")
        fit_dialog(self, 960, 680)

    def change(self, mode):
        self.canvas.mode = mode
        self.canvas.update()
        self.size_slider.setEnabled(mode in ("Paint", "Erase"))
        missing = mode == "Select object" and bool(self.install.missing("segment"))
        self.get_model.setVisible(missing)
        self.note.setText("Download SlimSAM to select objects, or use Select similar color." if missing else
                          "Click inside the area to add it. Use Invert for the background." if mode.startswith("Select")
                          else "Only the highlighted area will change. Clear the mask to edit the whole image.")
        if not missing:
            self.note.setText(self.note.text() + " Arrow keys move the cursor; Space applies the tool.")

    def modify(self, action):
        c = self.canvas
        if action == "Undo":
            if c.undo:
                c.mask = c.undo.pop()
        else:
            c.remember()
            if action == "Clear":
                c.mask.fill(Qt.GlobalColor.black)
            else:
                c.mask.invertPixels()
        c.update()

    def select(self, point):
        use_sam = self.canvas.mode == "Select object"
        if use_sam and self.install.missing("segment"):
            self.change(self.canvas.mode)
            return
        folder = str(self.install.models / "slimsam") if use_sam else ""
        process = self.process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("HF_HUB_OFFLINE", "1")
        process.setProcessEnvironment(env)
        self.note.setText("Selecting on CPU…")
        self.setEnabled(False)

        def finish(*_):
            if self.process is None:
                return
            self.setEnabled(True)
            self.process = None
            selected = QImage.fromData(process.readAllStandardOutput())
            if selected.size() == self.canvas.image.size():
                self.canvas.remember()
                p = QPainter(self.canvas.mask)
                p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Lighten)
                p.drawImage(0, 0, selected)
                p.end()
                self.canvas.update()
                self.change(self.canvas.mode)
            else:
                details = bytes(process.readAllStandardError()).decode(errors="replace").strip()
                self.note.setText("Selection failed: " + (details[-240:] or process.errorString()))
            process.deleteLater()

        process.finished.connect(finish)
        process.errorOccurred.connect(finish)
        process.start(str(self.install.python), [str(Path(__file__).with_name("image_select.py")),
                                                str(int(point.x())), str(int(point.y())), folder])
        process.write(png(self.canvas.image))
        process.closeWriteChannel()

    def reject(self):
        if self.process:
            self.process.kill()
        super().reject()
