"""Conversational image creation: descriptions and screenshots in, finished images out."""
import json
import secrets
import time
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QSize, Qt, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices, QImage, QPixmap
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from image_page import Prompt, engine_size, framed, image_size, read_image, trim
from image_tools import png


class CreateChat(QWidget):
    def __init__(self, host, images):
        super().__init__()
        self.host, self.images = host, images
        self.attached = QImage()
        self.last_image = QImage()
        self.last_prompt = ""
        self.turns = []
        self.busy = False
        self.current = None
        self.images.file_progress.connect(self.file_progress)
        self.images.files_finished.connect(self.files_finished)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        header = QHBoxLayout()
        header.setContentsMargins(24, 15, 20, 12)
        header.setSpacing(8)
        header.addWidget(QLabel("Create", objectName="title"))
        header.addStretch()
        self.new = QPushButton("New chat")
        self.new.clicked.connect(self.new_chat)
        self.open_folder = QPushButton("Open images")
        self.open_folder.clicked.connect(self.open_images)
        header.addWidget(self.open_folder)
        header.addWidget(self.new)
        root.addLayout(header)

        self.transcript = QWidget()
        self.chat_layout = QVBoxLayout(self.transcript)
        self.chat_layout.setContentsMargins(24, 12, 24, 20)
        self.chat_layout.setSpacing(12)
        self.empty = QLabel("What do you want to make?\n\nDescribe the image, or attach a screenshot and say what should change.",
                            objectName="muted", alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        self.chat_layout.addWidget(self.empty, 1)
        self.chat_layout.addStretch()
        self.scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        self.scroll.setWidget(self.transcript)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        root.addWidget(self.scroll, 1)

        composer = QFrame(objectName="chatComposer")
        box = QVBoxLayout(composer)
        box.setContentsMargins(20, 10, 20, 14)
        box.setSpacing(6)
        self.engine_state = QLabel(objectName="muted", wordWrap=True)
        self.engine_state.hide()
        box.addWidget(self.engine_state)
        self.attachment = QFrame(objectName="chatAttachment")
        self.attachment.hide()
        attach_row = QHBoxLayout(self.attachment)
        attach_row.setContentsMargins(6, 4, 6, 4)
        self.thumb = QLabel()
        attach_row.addWidget(self.thumb)
        self.attach_name = QLabel(objectName="muted")
        attach_row.addWidget(self.attach_name, 1)
        remove = QPushButton("Remove", objectName="linkbtn")
        remove.clicked.connect(lambda: self.attach(QImage()))
        attach_row.addWidget(remove)
        box.addWidget(self.attachment)
        self.input = Prompt(objectName="chatInput", accessibleName="Describe what you want", tabChangesFocus=True,
                            placeholderText="Describe what you want to make…")
        self.input.setMinimumHeight(70)
        self.input.setMaximumHeight(135)
        self.input.attached.connect(self.attach)
        self.input.files.connect(self.load_files)
        self.input.submitted.connect(self.send)
        box.addWidget(self.input)
        tools = QHBoxLayout()
        tools.setSpacing(8)
        self.add = QPushButton("Add image…")
        self.add.clicked.connect(self.choose)
        tools.addWidget(self.add)
        tools.addWidget(QLabel("Shift+Enter for a new line", objectName="muted"))
        tools.addStretch()
        self.send_button = QPushButton("Send", objectName="primary")
        self.send_button.clicked.connect(self.send)
        self.send_button.setToolTip("Enter to send · Shift+Enter for a new line")
        tools.addWidget(self.send_button)
        box.addLayout(tools)
        root.addWidget(composer)

        self.stage_timer = QTimer(self, interval=450, timeout=self.watch_stage)
        self.update_controls()

    def on_shown(self):
        self.input.setFocus()

    def update_controls(self):
        self.new.setEnabled(not self.busy)
        self.add.setEnabled(not self.busy)
        self.send_button.setText("Stop" if self.busy else "Send")

    def open_images(self):
        folder = self.images.store / "Create"
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def new_chat(self):
        if self.busy:
            return
        self.turns.clear()
        self.last_image = QImage()
        self.last_prompt = ""
        self.attach(QImage())
        while self.chat_layout.count() > 1:
            widget = self.chat_layout.takeAt(0).widget()
            if widget is not None and widget is not self.empty:
                widget.deleteLater()
        self.chat_layout.insertWidget(0, self.empty, 1)
        self.empty.show()
        self.input.clear()
        self.engine_state.clear()
        self.engine_state.hide()
        self.input.setFocus()

    def attach(self, image):
        if not image.isNull():
            try:
                image_size(image)
            except ValueError as error:
                QMessageBox.warning(self, "Add image", str(error))
                return
        self.attached = QImage(image)
        self.attachment.setVisible(not image.isNull())
        if not image.isNull():
            self.thumb.setPixmap(QPixmap.fromImage(image).scaled(
                56, 56, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            self.attach_name.setText(f"Input image · {image.width()} × {image.height()}")
        self.input.setFocus()
        self.update_controls()

    def choose(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add image", "", "Images (*.jpg *.jpeg *.png *.webp *.bmp);;All files (*)")
        if paths:
            self.load_files(paths[:1])

    def load_files(self, paths):
        if not paths:
            return
        image = read_image(paths[0])
        if image.isNull():
            QMessageBox.warning(self, "Add image", f"Couldn’t read {Path(paths[0]).name}.")
        else:
            self.attach(image)

    def file_progress(self, key, text, percent):
        if key in ("assistant", "turbo"):
            self.engine_state.setText(f"Getting image tools ready… {percent}%")
            self.engine_state.show()

    def files_finished(self):
        if not self.busy:
            self.engine_state.setText("Files are ready.")
            self.engine_state.show()

    def bubble(self, right=False, assistant=False):
        frame = QFrame(objectName="chatAssistant" if assistant else "chatUser")
        frame.setMaximumWidth(650)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 9, 12, 10)
        layout.setSpacing(7)
        wrap = QWidget()
        line = QHBoxLayout(wrap)
        line.setContentsMargins(0, 0, 0, 0)
        if right:
            line.addStretch()
        line.addWidget(frame)
        if not right:
            line.addStretch()
        self.empty.hide()
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, wrap)
        return frame, layout, wrap

    def add_user(self, text, image):
        _, layout, _ = self.bubble(right=True)
        if not image.isNull():
            pic = QLabel()
            pixmap = QPixmap.fromImage(image).scaled(
                460, 360, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            pic.setPixmap(pixmap)
            pic.setAlignment(Qt.AlignmentFlag.AlignLeft)
            layout.addWidget(pic)
        label = QLabel(text, wordWrap=True, textFormat=Qt.TextFormat.PlainText,
                       textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(label)
        self.turns.append({"role": "user", "text": text, "image": image})
        self.scroll_latest()

    def add_assistant(self, text="", *, working=False):
        _, layout, _ = self.bubble(assistant=True)
        label = QLabel(text, wordWrap=True, textFormat=Qt.TextFormat.PlainText,
                       textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setVisible(bool(text))
        if working:
            label.setText("…")
        layout.addWidget(label)
        message = {"layout": layout, "label": label}
        self.turns.append({"role": "assistant", **message})
        self.scroll_latest()
        return message

    def scroll_latest(self):
        def scroll():
            bar = self.scroll.verticalScrollBar()
            bar.setValue(bar.maximum())
        QTimer.singleShot(0, scroll)
        QTimer.singleShot(80, scroll)

    def watch_stage(self):
        if not self.busy:
            return
        stage = self.images.activity.text().strip()
        if stage:
            self.engine_state.setText(stage.replace("ComfyUI", "image engine"))
            self.engine_state.show()

    @staticmethod
    def chat_size(source):
        if source.isNull():
            return 1024, 1024
        ratio = source.width() / source.height()
        if ratio >= 1:
            width = 1280 if ratio >= 1.2 else 1024
            height = max(256, round(width / ratio))
        else:
            height = 1280 if ratio <= .83 else 1024
            width = max(256, round(height * ratio))
        return width, height

    def send(self):
        if self.busy:
            self.stop()
            return
        text = self.input.toPlainText().strip()
        if not text and self.attached.isNull():
            return
        if self.images.active:
            message = self.add_assistant("Another image task is still running. Finish it or stop it before sending this.")
            self.engine_state.setText(message["label"].text())
            self.engine_state.show()
            return
        if self.images.install.problem():
            self.add_assistant("The local image engine needs a one-time setup first.")
            self.images.configure()
            return
        omni = "chatrlabs-omni-lora-v0.2-bf16.safetensors"
        qwen = not self.images.install.missing("qwen")
        use_omni = qwen and omni in self.images.install.loras("qwen")
        model = "qwen" if use_omni else next(
            (key for key in ("turbo", "qwen", "flux") if not self.images.install.missing(key)), None)
        missing = "assistant" if self.images.install.missing("assistant") else None if model else "turbo"
        if missing:
            title = "prompt writer" if missing == "assistant" else "image model"
            self.add_assistant(f"Getting the {title} ready in the background. Send this again when it finishes.")
            self.images.model_details(missing, download=True)
            return
        if not self.images.engine_available():
            return
        source = QImage(self.attached) if not self.attached.isNull() else QImage(self.last_image)
        self.add_user(text or "Use this image.", QImage(self.attached))
        self.input.clear()
        self.attach(QImage())
        message = self.add_assistant(working=True)
        self.current = message
        self.busy = True
        self.images.cancelled.clear()
        self.images.idle.stop()
        self.update_controls()
        self.engine_state.setText("Understanding your request…")
        self.engine_state.show()
        self.stage_timer.start()
        width, height = self.chat_size(source)
        render_width, render_height = engine_size(width, height)
        seed = secrets.randbelow(2**31)
        render_options = {"lora": omni, "strength": 1.0, "steps": 35, "cfg": 5.0, "negative": " "} if use_omni else {}

        def work():
            pix = None if source.isNull() else source.scaled(
                896, 896, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            prompt = self.images.engine.suggest(png(pix) if pix else None, text, self.images.cancelled)
            if self.images.cancelled.is_set():
                raise InterruptedError
            reference = None
            if not source.isNull():
                reference = self.images.engine.upload(png(framed(source, width, height)))
            started = time.monotonic()
            data, seconds = self.images.engine.render(
                model, prompt, render_width, render_height, seed, reference, self.images.cancelled, **render_options)
            return prompt, data, seconds if seconds is not None else time.monotonic() - started

        def done(result):
            self.stage_timer.stop()
            error = result if isinstance(result, Exception) else None
            if error or self.images.cancelled.is_set():
                self.images.stop_engine_task(error)
                message["label"].setText("Stopped." if self.images.cancelled.is_set()
                                         else f"Couldn’t finish: {error}")
                message["label"].show()
            else:
                prompt, data, seconds = result
                image = QImage.fromData(data)
                if image.isNull():
                    error = OSError("The engine returned an unreadable image.")
                elif image.size() != QSize(width, height):
                    image = trim(image, width, height)
                if not error:
                    try:
                        folder = self.images.store / "Create"
                        folder.mkdir(parents=True, exist_ok=True)
                        path = folder / datetime.now().strftime("%Y%m%d-%H%M%S-%f.png")
                        if (render_width, render_height) != (width, height):
                            if not image.save(str(path)):
                                raise OSError("Couldn’t save the image.")
                        else:
                            path.write_bytes(data)
                        path.with_suffix(".json").write_text(json.dumps(
                            {"request": text, "prompt": prompt, "model": model,
                             **({"lora": omni, "strength": 1.0} if use_omni else {}),
                             "width": width, "height": height, "seed": seed,
                             "edit": not source.isNull()}, indent=2))
                    except OSError as save_error:
                        error = save_error
                if error:
                    self.images.stop_engine_task(error)
                    message["label"].setText(f"Couldn’t finish: {error}")
                    message["label"].show()
                else:
                    self.images.stop_engine_task(None)
                    message["label"].hide()
                    self.show_result(message, image, path, prompt, seconds)
                    self.last_image = QImage(image)
                    self.last_prompt = prompt
                    self.turns[-1]["image"] = QImage(image)
                    self.turns[-1]["path"] = path
                    self.turns[-1]["prompt"] = prompt
            self.busy = False
            self.current = None
            self.update_controls()
            self.engine_state.clear()
            self.engine_state.hide()
            self.input.setFocus()
            self.images.finished.emit()

        def ready(error):
            if error or self.images.cancelled.is_set():
                done(error or InterruptedError())
                return
            self.images.connect_stream()
            self.images.background.run(work, done)

        self.images.start_engine(ready)

    def show_result(self, message, image, path, prompt, seconds):
        layout = message["layout"]
        pic = QLabel()
        width = min(620, image.width())
        scale = width / image.width()
        pic.setPixmap(QPixmap.fromImage(image).scaled(
            width, round(image.height() * scale), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))
        pic.setAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(pic)
        path_label = QLabel(str(path), wordWrap=True, objectName="muted",
                            textFormat=Qt.TextFormat.PlainText,
                            textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(path_label)
        tools = QHBoxLayout()
        tools.setSpacing(4)
        open_image = QPushButton("Open image", objectName="linkbtn")
        open_image.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))))
        tools.addWidget(open_image)
        toggle = QPushButton("Show prompt", objectName="linkbtn", checkable=True)
        detail = QLabel(prompt, wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText,
                        textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        detail.hide()
        toggle.toggled.connect(lambda checked: (detail.setVisible(checked),
                                                toggle.setText("Hide prompt" if checked else "Show prompt")))
        tools.addWidget(toggle)
        tools.addStretch()
        tools.addWidget(QLabel(f"{seconds:.1f} s", objectName="muted"))
        layout.addLayout(tools)
        layout.addWidget(detail)
        self.scroll_latest()

    def stop(self):
        if not self.busy:
            return
        self.images.cancel()
        self.send_button.setText("Stopping…")
        self.send_button.setEnabled(False)
