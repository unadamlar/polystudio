"""Speed tests against the running local server."""
import json
import math
import random
import secrets
import time
from pathlib import Path
from statistics import median

from PyQt6.QtCore import QIODevice, QSaveFile, QStandardPaths, Qt, QUrl
from PyQt6.QtGui import QColor
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from look import GREEN, GREY, icon
from model_files import QUANT_IN_NAME, model_path

HEADERS = ["Context", "Prefill\ntok/s", "Generation\ntok/s", "Overall\ntok/s", "Prompt", "Cached", "Output", "Total", "Time"]
HISTORY = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)) / "polystrata-studio" / "benchmarks"


def prompt(records):
    # Change the prefix before any shared text so repeats do fresh prefill.
    rng = random.Random(42)
    sites = ("Oakfield", "Riverside", "Hillcrest", "Southgate", "Lakeside")
    actions = ("inspected the route", "moved the equipment", "revised the schedule", "reviewed the budget")
    lines = [f"Project {secrets.randbelow(10**12):012d}. Field notes:"]
    for i in range(records):
        lines.append(f"Day {i + 1}. At {rng.choice(sites)} the team {rng.choice(actions)} "
                     f"and logged {rng.randrange(10, 99)} hours of work.")
    lines.append("Write a detailed report of at least 1,000 words comparing progress at each site. "
                 "Use examples from the notes and recommend next steps for each team.")
    return "\n".join(lines)


def measurement(data, elapsed):
    usage, timing = data.get("usage") or {}, data.get("timings") or {}
    if not isinstance(usage, dict) or not isinstance(timing, dict):
        raise TypeError("Unexpected token counts or timings.")
    prefill, generation = timing.get("prompt_per_second"), timing.get("predicted_per_second")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (prefill, generation)):
        raise ValueError("No usable prefill or generation timing. Check the server log and engine version.")
    inputs, outputs, cached = usage.get("prompt_tokens"), usage.get("completion_tokens"), timing.get("cache_n")
    if not all(isinstance(v, int) for v in (inputs, outputs, cached)) or not (0 <= cached < inputs and outputs > 0):
        raise ValueError("The server did not report valid token counts.")
    total = inputs + outputs
    return prefill, generation, (total - cached) / elapsed, inputs, cached, outputs, total, elapsed


class Benchmarks(QWidget):
    def __init__(self, host):
        super().__init__(objectName="benchmark")
        self.host = host
        self.network = QNetworkAccessManager(self)
        self.reply = None
        self.waiting = None
        self.group = None
        self.picked = None
        self.message = ""
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.addWidget(QLabel("Benchmarks", objectName="title"))
        self.setup = QWidget()
        grid = QGridLayout(self.setup)
        grid.setContentsMargins(0, 6, 0, 6)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.model = QComboBox(placeholderText="Choose a configuration", accessibleName="Model and runtime")
        self.model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model.currentIndexChanged.connect(self.pick_model)
        self.details = QLabel(objectName="muted")
        model_head = QHBoxLayout()
        model_head.addWidget(QLabel("Model and runtime"), 1)
        model_head.addWidget(self.details)
        grid.addLayout(model_head, 0, 0)
        grid.addWidget(self.model, 1, 0)
        grid.addWidget(QLabel("Context"), 0, 1)
        self.mode = QButtonGroup(self)
        buttons = QHBoxLayout()
        buttons.setSpacing(0)
        for i, name in enumerate(("Short", "Long", "Both")):
            button = QPushButton(name, objectName="contextMode", checkable=True, checked=i == 0)
            button.setProperty("edge", ("first", "middle", "last")[i])
            self.mode.addButton(button, i)
            buttons.addWidget(button, 1)
        self.mode.idToggled.connect(lambda _, checked: checked and self.changed())
        self.options = QPushButton(icon("right"), "Options", objectName="flat", checkable=True,
                                   toolTip="Adjust prompt sizes, output limit and runs, or add a name and note.")
        context = QHBoxLayout()
        context.addLayout(buttons, 1)
        context.addWidget(self.options)
        grid.addLayout(context, 1, 1)

        panel = QWidget(visible=False)
        grid.addWidget(panel, 2, 0, 1, 2)
        self.options.toggled.connect(panel.setVisible)
        self.options.toggled.connect(lambda opened: self.options.setIcon(icon("down" if opened else "right")))
        fields = QGridLayout(panel)
        fields.setContentsMargins(0, 12, 0, 0)
        fields.setHorizontalSpacing(18)
        fields.setVerticalSpacing(6)
        for i in range(4):
            fields.setColumnStretch(i, 1)
        sizes_row = QHBoxLayout()
        sizes_row.setSpacing(18)
        self.lengths = []
        for name, sizes in (("Short", (256, 512, 1024, 2048)), ("Long", (4096, 8192, 16384, 32768, 65536, 120000))):
            field = QWidget()
            col = QVBoxLayout(field)
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(6)
            size = QComboBox(accessibleName=f"{name} prompt")
            for n in sizes:
                size.addItem(f"≈ {n:,} tokens", n)
            size.setCurrentIndex(1)
            size.currentIndexChanged.connect(self.changed)
            col.addWidget(QLabel(f"{name} prompt"))
            col.addWidget(size)
            sizes_row.addWidget(field, 1)
            self.lengths.append((name, size))
        fields.addLayout(sizes_row, 0, 0, 2, 2)
        self.output = QSpinBox(minimum=16, maximum=4096, value=128, singleStep=16)
        self.runs = QSpinBox(minimum=1, maximum=10, value=3)
        self.output.valueChanged.connect(self.changed)
        self.runs.valueChanged.connect(self.changed)
        for i, (title, control) in enumerate((("Max output tokens", self.output), ("Runs per context", self.runs)), 2):
            control.setAccessibleName(title)
            fields.addWidget(QLabel(title), 0, i)
            fields.addWidget(control, 1, i)
        self.run_name, self.note = QLineEdit(), QLineEdit()
        fields.setRowMinimumHeight(2, 6)
        for col, title, field in ((0, "Benchmark name", self.run_name), (2, "Short note", self.note)):
            field.setPlaceholderText("Optional")
            field.setAccessibleName(title)
            fields.addWidget(QLabel(title), 3, col, 1, 2)
            fields.addWidget(field, 4, col, 1, 2)
        layout.addWidget(self.setup)
        self.run = QPushButton("Run benchmark", objectName="primary")
        self.run.clicked.connect(self.start)
        self.download = QPushButton("Download models", objectName="primary")
        self.download.clicked.connect(lambda: self.host.show_discover())
        self.stop = QPushButton("Cancel", visible=False)
        self.stop.clicked.connect(lambda: self.cancel())
        self.status = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        controls = QHBoxLayout()
        controls.addWidget(self.download)
        controls.addWidget(self.run)
        controls.addWidget(self.stop)
        controls.addWidget(self.status, 1)
        layout.addLayout(controls)
        self.progress = QProgressBar(textVisible=False, value=0)
        self.progress.setFixedHeight(5)
        policy = self.progress.sizePolicy()
        policy.setRetainSizeWhenHidden(True)        # no jump when a run starts
        self.progress.setSizePolicy(policy)
        layout.addWidget(self.progress)
        heading = QHBoxLayout()
        self.results_title = QLabel("RESULTS", objectName="caption")
        heading.addWidget(self.results_title, 1)
        self.edit = QPushButton("Edit name and note…", objectName="small", enabled=False)
        self.edit.clicked.connect(self.edit_result)
        heading.addWidget(self.edit)
        self.delete = QPushButton("Delete benchmark…", objectName="small", enabled=False)
        self.delete.clicked.connect(self.delete_result)
        heading.addWidget(self.delete)
        self.copy = QPushButton("Copy results", objectName="small", enabled=False)
        self.copy.clicked.connect(self.copy_results)
        heading.addWidget(self.copy)
        layout.addLayout(heading)
        self.history_error = QLabel(objectName="problemtext", wordWrap=True, visible=False, textFormat=Qt.TextFormat.PlainText)
        layout.addWidget(self.history_error)
        self.results = QTreeWidget(indentation=14)
        self.results.itemSelectionChanged.connect(self.update_result_actions)
        self.results.setHeaderLabels(HEADERS)
        header = self.results.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(0, 185)
        header.setMinimumSectionSize(76)
        for i in range(1, len(HEADERS)):
            self.results.headerItem().setTextAlignment(i, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.results, 1)
        self.blank = QWidget()
        blank = QVBoxLayout(self.blank)
        blank.setAlignment(Qt.AlignmentFlag.AlignCenter)
        blank.setSpacing(8)
        self.blank_icon = QLabel(alignment=Qt.AlignmentFlag.AlignCenter, pixmap=icon("benchmark", GREY).pixmap(40, 40))
        self.blank_title = QLabel(objectName="blanktitle", alignment=Qt.AlignmentFlag.AlignCenter)
        self.blank_text = QLabel(objectName="muted", wordWrap=True, alignment=Qt.AlignmentFlag.AlignCenter)
        self.blank_text.setFixedWidth(400)
        for w in (self.blank_icon, self.blank_title, self.blank_text):
            blank.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.blank, 1)
        self.footnote = QLabel("Expand a context for individual runs. The summary shows the median of each column.\n"
                                "Prefill and generation use engine timings. Overall counts uncached prompt and output "
                                "tokens per second over the full request. Total includes cached tokens.",
                                objectName="muted", wordWrap=True)
        layout.addWidget(self.footnote)
        self.load_history()
        self.show_results()

    def load_history(self):
        for path in sorted(HISTORY.glob("*.json")):
            try:
                self.add_group(path, json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
                self.history_error.setText(f"Couldn’t read benchmark history from {path}.")
                self.history_error.show()
        if self.results.topLevelItemCount():
            self.results.setCurrentItem(self.results.topLevelItem(0))

    def show_results(self):
        has = bool(self.results.topLevelItemCount())
        for w in (self.results_title, self.results, self.footnote, self.edit, self.delete, self.copy):
            w.setVisible(has)
        self.blank.setVisible(not has)
        if self.model.count():
            self.blank_title.setText("No benchmarks yet")
            self.blank_text.setText("Run one above to see how fast the model reads a prompt and writes a reply. "
                                    "Each run is saved here.")
        else:
            self.blank_title.setText("Nothing to benchmark yet")
            self.blank_text.setText("Download a model or import a GGUF to measure how fast it reads a prompt "
                                    "and writes a reply on this machine.")

    def save_group(self, group):
        try:
            HISTORY.mkdir(parents=True, exist_ok=True)
            data = json.dumps(group.entry, ensure_ascii=False, indent=2).encode()
            file = QSaveFile(str(group.path))
            if not file.open(QIODevice.OpenModeFlag.WriteOnly) or file.write(data) != len(data) or not file.commit():
                raise OSError(file.errorString())
        except OSError as e:
            self.history_error.setText(f"Couldn’t save this benchmark. Use Copy results before closing Studio. {e}")
            self.history_error.show()

    def active(self):
        return self.waiting is not None or self.reply is not None

    def set_models(self, models):
        self.model.blockSignals(True)
        self.model.clear()
        labels = [label for _, label in models]
        for path, label in models:
            if labels.count(label) > 1:
                label += f"  ·  {path.stem.removeprefix('strata-')}"
            self.model.addItem(label, path)
        if self.picked and self.model.findData(self.picked) < 0:
            self.picked = None
        self.model.blockSignals(False)
        self.model.setEnabled(bool(models))
        self.setup.setVisible(bool(models))
        self.download.setVisible(not models)
        self.show_results()
        self.changed()

    def pick_model(self):
        self.picked = self.model.currentData()
        self.changed()

    def selected(self):
        mode = self.mode.checkedId()
        return [(name, size.currentData()) for i, (name, size) in enumerate(self.lengths) if mode in (i, 2)]

    def changed(self):
        for i, (_, size) in enumerate(self.lengths):
            size.parentWidget().setVisible(self.mode.checkedId() in (i, 2))
            self.mode.button(i).setToolTip(size.currentText())
        self.mode.button(2).setToolTip(" and ".join(size.currentText() for _, size in self.lengths))
        self.message = ""
        self.progress.setValue(0)
        self.refresh()

    def refresh(self):
        self.progress.setVisible(self.active())
        srv = self.host.srv
        health = srv.get("health") or {}
        loaded = srv.get("loaded")
        if self.reply:
            if srv.get("running") and srv["running"] != self.identity:
                self.cancel("The running model changed. Start a new benchmark.")
            else:
                self.status.setText(f"{self.step}  ·  {time.monotonic() - self.started:.0f} s")
            return
        if self.waiting is not None:
            elapsed = time.monotonic() - self.waiting
            if self.host.launching:
                self.status.setText(f"Preparing model…  {elapsed:.0f} s")
            elif srv.get("state") == "failed" or not srv.get("source") or elapsed > 600:
                self.finish("Model did not start. Check the server log in My models.")
            elif loaded != self.model.currentData():
                self.finish("The model changed while loading. Benchmark cancelled.")
            elif not health:
                self.status.setText(f"Loading model…  {elapsed:.0f} s")
            elif srv.get("answering"):
                self.finish("The model is busy. Try again when the reply finishes.")
            else:
                self.begin()
            return

        target = self.picked or loaded or self.host.selected()[0]
        if self.model.currentData() != target:
            self.model.blockSignals(True)
            self.model.setCurrentIndex(self.model.findData(target))
            self.model.blockSignals(False)
            self.message = ""
        path = self.model.currentData()
        self.run.setVisible(bool(self.model.count()))
        current = path and path == loaded
        limit, problem = 0, ""
        if current and health:
            limit = health.get("max_context") or 0
            action = "Run benchmark"
            state = "Loaded" if health.get("loaded") else "Idle"
        elif current:
            action, state = "Benchmark when ready", "Loading"
        else:
            action = "Switch and benchmark" if srv.get("source") else "Start and benchmark"
            state = ""
            if path:
                limit, problem = self.host.benchmark_details(path)
        self.details.setText("  ·  ".join(x for x in (state, f"{limit:,} token window" if limit else "") if x))
        self.run.setText(action)
        if not path:
            problem = "Choose a model to benchmark." if self.model.count() else "Choose Download models to search or import a GGUF."
        elif self.host.busy():
            problem = "Wait for Studio to finish its current task."
        elif self.host.downloading():
            problem = "Wait for the downloads to finish."
        elif srv.get("answering"):
            problem = "Wait for the current reply to finish."
        elif not problem:
            problem = self.size_problem(limit)
        self.run.setEnabled(not problem)
        runs = len(self.selected()) * self.runs.value()
        note = f"One warm-up, then {runs} measured run{'s' if runs != 1 else ''}."
        if current and self.host.needs_restart():
            note = "Uses the running settings. Restart to include your changes."
        elif not current and srv.get("source"):
            note = f"This will stop {srv['label']} and load the selected model."
        self.status.setText(problem or self.message or note)

    def size_problem(self, limit):
        if limit and max(n for _, n in self.selected()) + self.output.value() > limit:
            return f"Prompt and output exceed the {limit:,} token window. Reduce either in Options."
        return ""

    def start(self):
        self.host.poll()
        if not self.run.isEnabled() or self.active():
            return
        path = self.model.currentData()
        if path != self.host.srv.get("loaded") and not self.host.start(path=path):
            return
        self.waiting = time.monotonic()
        self.progress.setRange(0, len(self.selected()) * self.runs.value())
        self.progress.setValue(0)
        self.setup.setEnabled(False)
        self.run.hide()
        self.stop.show()
        self.host.update_buttons()

    def begin(self):
        self.waiting = None
        self.server = self.host.srv
        health = self.server["health"]
        _, config = self.host.by_name(self.model.currentData().name)
        if not config or (config.get("model_name") and config["model_name"] != health.get("model")):
            self.finish("The server is running a different model. Check My models.")
            return
        limit = health.get("max_context")
        if problem := self.size_problem(limit):
            self.finish(problem)
            return
        gguf = Path(model_path(config) or "").name
        quant = QUANT_IN_NAME.search(gguf)
        runtime = config.get("runtime", "PolyStrata")
        version = self.server.get("version") or ""
        self.meta = {"runtime": runtime, "version": version, "gguf": gguf,
                     "quant": quant[1] if quant else "", "context": limit}
        context_text = f"{limit:,} token window" if limit else ""
        self.details.setText("  ·  ".join(x for x in (runtime, version, context_text) if x))
        self.identity = (self.server["since"], self.server["port"], health["model"])
        self.pending = self.selected()
        self.step = "Warming up…"
        self.chat("Describe how a river forms.", 8, self.next_context)

    def cancel(self, message="Cancelled. Completed runs are still listed."):
        if self.waiting is not None:
            self.finish("Benchmark cancelled. The model will continue loading.")
        elif self.reply:
            reply = self.reply
            self.finish(message)
            reply.abort()

    def finish(self, message):
        self.waiting = None
        self.reply = None
        self.group = None
        self.update_result_actions()
        self.message = message
        self.setup.setEnabled(True)
        self.run.show()
        self.stop.hide()
        self.host.update_buttons()

    def post(self, path, body, then):
        req = QNetworkRequest(QUrl(f"http://127.0.0.1:{self.server['port']}/v1/{path}"))
        req.setAttribute(QNetworkRequest.Attribute.RedirectPolicyAttribute, QNetworkRequest.RedirectPolicy.ManualRedirectPolicy)
        req.setRawHeader(b"Content-Type", b"application/json")
        if self.server.get("key"):
            req.setRawHeader(b"Authorization", f"Bearer {self.server['key']}".encode())
        req.setTransferTimeout(30 * 60 * 1000)
        self.status.setText(self.step)
        self.started = time.monotonic()
        self.reply = reply = self.network.post(req, json.dumps(body).encode())

        def done():
            elapsed = time.monotonic() - self.started
            reply.deleteLater()
            if self.reply is not reply:
                return
            try:
                raw = bytes(reply.readAll())
                data = json.loads(raw) if raw else {}
                if not isinstance(data, dict):
                    raise TypeError("Unexpected server response.")
                if reply.error() != QNetworkReply.NetworkError.NoError or data.get("error"):
                    error = data.get("error")
                    raise ValueError(error.get("message") if isinstance(error, dict) else error or reply.errorString())
                if data.get("model") and data["model"] != self.identity[2]:
                    raise ValueError("The running model changed.")
                then(data, elapsed)
            except (TypeError, ValueError) as e:
                self.finish(f"Benchmark stopped. {e}")

        reply.finished.connect(done)

    def chat(self, text, tokens, then):
        # Omitting model keeps switch-on-request servers on the current model.
        self.post("chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": tokens,
                                      "temperature": 0, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}, then)

    def next_context(self, *_):
        if not self.pending:
            self.finish("Benchmark complete.")
            self.host.poll()
            return
        self.name, self.target = self.pending.pop(0)
        self.samples = []
        self.step = f"Sizing the {self.name.lower()} prompt…"
        self.records = self.target // 22
        self.attempts = 0
        self.count()

    def count(self):
        self.attempts += 1
        self.post("messages/count_tokens", {"messages": [{"role": "user", "content": prompt(self.records)}],
                                            "thinking": {"type": "disabled"}}, self.sized)

    def sized(self, data, _elapsed):
        n = data.get("input_tokens")
        if not isinstance(n, int) or n <= 0:
            raise ValueError("The server could not count prompt tokens.")
        if abs(n - self.target) > max(16, self.target * .01) and self.attempts < 4:
            self.records = min(self.target, max(1, round(self.records * self.target / n)))
            self.count()
            return
        limit = self.server["health"].get("max_context") or 0
        if limit and n + self.output.value() > limit:
            raise ValueError("The measured prompt and output exceed the context window. Choose a smaller size.")
        self.run_sample()

    def run_sample(self):
        self.step = f"{self.name} context  ·  Run {len(self.samples) + 1} of {self.runs.value()}"
        self.chat(prompt(self.records), self.output.value(), self.record)

    def record(self, data, elapsed):
        sample = measurement(data, elapsed)
        if self.group is None:
            limit = self.meta["context"]
            context = f"{limit:,} token context" if limit else ""
            label = self.model.currentText()
            quant = self.meta["quant"]
            title = "  ·  ".join(part for part in (
                label, self.meta["version"], quant if quant.lower() not in label.lower() else "", context,
                time.strftime("%Y-%m-%d %H:%M:%S"), f"up to {self.output.value()} output tokens") if part)
            self.group = self.add_group(HISTORY / f"{time.time_ns()}.json", {
                **self.meta, "title": title, "name": self.run_name.text(), "note": self.note.text(), "contexts": []})
            self.run_name.clear()
            self.note.clear()
            self.results.setCurrentItem(self.group)
            self.results.scrollToTop()
        if not self.samples:
            self.summary = QTreeWidgetItem(self.group)
            self.group.entry["contexts"].append({"label": f"{self.name} · {self.target:,}", "runs": self.samples})
        self.samples.append({"values": sample, "name": "", "note": ""})
        self.show_context(self.summary, self.group.entry["contexts"][-1])
        self.save_group(self.group)
        self.progress.setValue(self.progress.value() + 1)
        if len(self.samples) < self.runs.value():
            self.run_sample()
        else:
            self.next_context()

    def add_group(self, path, entry):
        group = QTreeWidgetItem([entry["title"]])
        group.setToolTip(0, entry.get("gguf", ""))
        group.path, group.entry = path, entry
        self.label_result(group, entry["name"], entry["note"])
        for context in entry["contexts"]:
            self.show_context(QTreeWidgetItem(group), context)
        self.results.insertTopLevelItem(0, group)
        group.setFirstColumnSpanned(True)
        group.setExpanded(True)
        self.copy.setEnabled(True)
        self.show_results()
        return group

    def show_context(self, summary, context):
        runs = context["runs"]
        for run in runs[summary.childCount():]:
            values = run["values"]
            if len(values) != len(HEADERS) - 1 or not all(math.isfinite(v) for v in values):
                raise ValueError("Invalid benchmark measurements")
            item = QTreeWidgetItem(summary)
            item.entry = run
            self.row(item, f"Run {summary.childCount()}", values)
            self.label_result(item, run["name"], run["note"])
        columns = zip(*(run["values"] for run in runs))
        self.row(summary, f"{context['label']} ({len(runs)})", [median(col) for col in columns])

    @staticmethod
    def row(item, name, values):
        item.setText(0, name)
        for i, v in enumerate(values, 1):
            item.setText(i, f"{v:,.1f}" if i <= 3 else f"{v:.2f} s" if i == 8 else f"{v:,}")
            item.setTextAlignment(i, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if i <= 3:
                item.setForeground(i, QColor(GREEN))

    @staticmethod
    def label_result(item, name, note):
        name, note = (" ".join(text.split()) for text in (name, note))
        item.original = getattr(item, "original", item.text(0))
        item.entry.update(name=name, note=note)
        parts = (item.original, name) if item.parent() else (name, item.original)
        label = "  ·  ".join(part for part in parts if part)
        item.setText(0, label + (f"\n{note}" if note else ""))
        item.setToolTip(0, item.text(0))

    def selected_group(self):
        items = self.results.selectedItems()
        item = items[0] if items else None
        while item and item.parent():
            item = item.parent()
        return item

    def update_result_actions(self):
        group = self.selected_group()
        self.edit.setEnabled(group is not None)
        self.delete.setEnabled(group is not None and group is not self.group)

    def delete_result(self):
        group = self.selected_group()
        if not group or group is self.group:
            return
        question = f"Delete this benchmark and all its runs and notes?\n\n{group.text(0)}"
        buttons = QMessageBox.StandardButton
        if QMessageBox.question(self, "Delete benchmark", question, buttons.Yes | buttons.No, buttons.No) != buttons.Yes:
            return
        try:
            group.path.unlink(missing_ok=True)
        except OSError as e:
            QMessageBox.warning(self, "Delete benchmark", f"Couldn’t delete this benchmark. {e}")
            return
        index = self.results.indexOfTopLevelItem(group)
        self.results.takeTopLevelItem(index)
        count = self.results.topLevelItemCount()
        self.copy.setEnabled(bool(count))
        self.show_results()
        if count:
            self.results.setCurrentItem(self.results.topLevelItem(min(index, count - 1)))

    def edit_result(self):
        item = self.results.currentItem()
        if not item:
            return
        if item.parent() and not item.parent().parent():
            item = item.parent()  # A context summary belongs to the whole benchmark.
        dialog = QDialog(self, windowTitle="Edit run" if item.parent() else "Edit benchmark")
        form = QFormLayout(dialog)
        title = getattr(item, "original", item.text(0))
        if item.parent():
            title = f"{item.parent().text(0)}  ·  {title}"
        form.addRow(QLabel(title, textFormat=Qt.TextFormat.PlainText, wordWrap=True))
        name = QLineEdit(item.entry["name"], minimumWidth=340)
        note = QLineEdit(item.entry["note"])
        form.addRow("Name", name)
        form.addRow("Short note", note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec():
            self.label_result(item, name.text(), note.text())
            self.save_group(item.parent().parent() if item.parent() else item)
        dialog.deleteLater()

    def copy_results(self):
        rows = ["\t".join(HEADERS).replace("\n", " ")]
        for i in range(self.results.topLevelItemCount()):
            group = self.results.topLevelItem(i)
            rows.append(group.text(0).replace("\n", "  ·  "))
            for j in range(group.childCount()):
                context = group.child(j)
                for item in [context, *(context.child(k) for k in range(context.childCount()))]:
                    rows.append("\t".join(item.text(c) for c in range(len(HEADERS))).replace("\n", "  ·  "))
        QApplication.clipboard().setText("\n".join(rows))
