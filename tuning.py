"""Compare settings on disposable, single-model servers."""
import http.client
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import median

import psutil
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout

import llamacpp
import polystrata
from benchmark import measurement, prompt
from installer import Background, NO_WINDOW
from schema import QWEN4


def candidates(values, supported, cores, arch=None):
    """Return only the edits to preview, keeping the model and context fixed."""
    options = [("Current settings", {})]
    llama = "--gpu-layers" in values
    path = "--spec-draft-model" if llama else "--draft-model"
    external = values.get(path)
    if external:
        if llama:
            options.append(("Without drafter", {path: None, "--spec-type": None, "--spec-draft-n-max": None,
                                                 "--spec-draft-ngl": None}))
            if values.get("--spec-type") in ("draft-dflash", "draft-dflash2"):
                n = "4" if values.get("--spec-draft-n-max") == "8" else "8"
                options.append((f"Draft up to {n} tokens", {"--spec-draft-n-max": n}))
                cpu = values.get("--spec-draft-ngl") != "0"
                size = "15" if cpu and arch == "muse-glimmer" else "8"
                options.append((("CPU" if cpu else "GPU") + f" drafter · {size} tokens",
                                {"--spec-draft-ngl": "0" if cpu else "auto", "--spec-draft-n-max": size}))
        else:
            options.append(("Without external drafter", {path: None}))
    threads = str(cores if values.get("--threads") != str(cores) else max(1, cores // 2))
    options.append((f"{threads} CPU threads", {"--threads": threads}))
    if llama and "," not in (values.get("--fit-target") or ""):
        options.append(("Auto GPU · 512 MiB free", {"--gpu-layers": "auto", "--fit-target": "512"}))
        if not external:
            options.append(("Auto GPU · 512 MiB free · " + threads + " threads",
                            {"--gpu-layers": "auto", "--fit-target": "512", "--threads": threads}))
    elif not llama:
        if not values.get("--no-draft"):
            options.append(("Draft window 4", {"--window": "4"}))
        options.append(("Overlap layer transfers", {"--stage-ring": "1", "--stage-next": "1"}))
        if arch in QWEN4 and not values.get("--lock-experts"):
            # Compare one variable at a time around the same 8 GiB configuration.
            base = {"--ram-experts-mib": "8192"}
            direct = sys.platform in ("linux", "darwin") and "--pool-uncached" in supported
            if direct:
                options.append(("8 GiB · file cache", {**base, "--pool-uncached": None}))
                base["--pool-uncached"] = True
            for gib in (6, 8, 10):
                title = f"{gib} GiB" + (" · direct reads" if direct else " · file cache")
                options.append((title, {**base, "--ram-experts-mib": str(gib * 1024)}))
            if not values.get("--max-vram-mib"):
                for reserve in ("768", "1024", "1536"):
                    options.append((f"8 GiB · reserve {reserve} MiB", {**base, "--vram-reserve-mib": reserve}))
    seen = set()
    for title, edits in options:
        if edits.keys() <= supported:
            change = {k: v for k, v in edits.items() if values.get(k) != v}
            key = tuple(sorted(change.items()))
            if key not in seen:
                seen.add(key)
                yield title, change


def launch(cfg, root, work, port):
    if cfg.get("runtime") == "llama.cpp":
        return llamacpp.command(dict(cfg, port=port)), llamacpp.profiles_dir()
    # The engine writes its learned expert choices back after a run.
    args = list(cfg["args"])
    if "--expert-profile" in args:
        i = args.index("--expert-profile") + 1
        source = Path(cfg.get("cwd") or root / "terminal") / args[i]
        profile = work / "experts.txt"
        if source.is_file():
            shutil.copyfile(source, profile)
        args[i] = str(profile)
    config = work / "trial.json"
    server = dict(cfg, host="127.0.0.1", port=port, log=str(work / "engine.log"),
                  args=args, args_written=args, user_args=[], api_key="")
    config.write_text(json.dumps(server), encoding="utf-8")
    return polystrata.command(root, config, port) + ["--host", "127.0.0.1"], root / "terminal"


def stop_process(proc):
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    proc.terminate()
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    for child in children:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass


class Trials:
    def __init__(self):
        self.cancelled = threading.Event()
        self.process = None
        self.prompts = [prompt(9) for _ in range(3)]

    def cancel(self):
        self.cancelled.set()
        proc = self.process
        if proc and proc.poll() is None:
            try:
                for child in psutil.Process(proc.pid).children(recursive=True):
                    child.terminate()
            except psutil.NoSuchProcess:
                pass
            proc.terminate()

    def measure(self, cfg, root, status):
        with tempfile.TemporaryDirectory(prefix="studio-tune-") as tmp:
            work = Path(tmp)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            cmd, cwd = launch(cfg, root, work, port)
            with (work / "server.log").open("wb") as log:
                proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
                                        stderr=subprocess.STDOUT, **NO_WINDOW)
                self.process = proc
                try:
                    return self.sample(cfg, port, status)
                except ChildProcessError:
                    with (work / "server.log").open("rb") as output:
                        output.seek(max(0, output.seek(0, 2) - 8192))
                        lines = output.read().decode(errors="replace").strip().splitlines()
                    if any("out of memory" in line.lower() for line in lines):
                        raise ValueError("Out of memory. Leave more GPU memory free or use fewer GPU layers.") from None
                    raise ValueError("Server exited during startup. " + "\n".join(lines[-3:])) from None
                finally:
                    if proc.poll() is None:
                        stop_process(proc)
                    self.process = None

    def sample(self, cfg, port, status):
        def request(path, body=None):
            data = json.dumps(body).encode() if body else None
            req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", data,
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600 if body else 1) as r:
                return json.load(r)

        deadline = time.monotonic() + 600
        llama = cfg.get("runtime") == "llama.cpp"
        while not self.cancelled.wait(.25):
            if self.process.poll() is not None:
                raise ChildProcessError
            if time.monotonic() >= deadline:
                raise ValueError("Server did not start in ten minutes.")
            try:
                health = request("health")
                if health.get("status") == "ok":
                    if llama:
                        health = llamacpp.health(request("props"), cfg)
                    if not health or health.get("model") != cfg["model_name"]:
                        raise ValueError("Another model answered.")
                    flag = "--ctx-size" if llama else "--max-context"
                    if flag in cfg["args"] and int(cfg["args"][cfg["args"].index(flag) + 1]) != health.get("max_context"):
                        raise ValueError("Server changed the requested context.")
                    break
            except urllib.error.HTTPError as e:
                if e.code != 503:
                    raise
            except OSError:
                continue
        samples = []
        offered = accepted = 0
        for i, text in enumerate(["Describe how a river forms.", *self.prompts]):
            if self.cancelled.is_set():
                raise InterruptedError
            status(f"Run {i} of 3" if i else "Warming up")
            start = time.monotonic()
            data = request("v1/chat/completions", {
                "messages": [{"role": "user", "content": text}], "stream": False,
                "max_tokens": 128 if i else 16, "temperature": 0, "seed": 42,
                "chat_template_kwargs": {"enable_thinking": False}})
            if i:
                sample = measurement(data, time.monotonic() - start)
                if sample[5] != 128:
                    raise ValueError("Reply ended before 128 tokens.")
                samples.append(sample)
                offered += data["timings"].get("draft_n") or 0
                accepted += data["timings"].get("draft_n_accepted") or 0
        if llama and not offered and {"draft-dflash", "draft-dflash2"}.intersection(cfg["args"]):
            raise ValueError("The server reported no DFlash draft tokens.")
        return samples, offered, accepted


class TuneDialog(QDialog):
    progress = pyqtSignal(int, str)
    result = pyqtSignal(int, object)

    def __init__(self, parent, root, plans, warning):
        super().__init__(parent, windowTitle="Tune generation speed")
        self.resize(780, 440)
        self.root, self.plans = root, plans
        self.worker = Background()
        self.trials = Trials()
        self.running = False
        self.scores = {}
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Each setting gets one warm-up and three 128-token runs on the same prompts. "
                                "Generation includes reasoning. Model and context stay fixed. " + warning, wordWrap=True))
        self.table = QTreeWidget(rootIsDecorated=False)
        self.table.setHeaderLabels(["Settings", "Prefill tok/s", "Generation tok/s", "Drafts kept", "Status"])
        self.table.setColumnWidth(0, 245)
        self.table.setColumnWidth(2, 125)
        for title, changes, _ in plans:
            row = QTreeWidgetItem(self.table, [title, "", "", "", "Waiting"])
            row.setToolTip(0, "\n".join(f"{k} {v or '(default)'}" for k, v in changes.items()))
        layout.addWidget(self.table)
        self.note = QLabel("Preview the winning settings before saving.", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        layout.addWidget(self.note)
        controls = QHBoxLayout()
        controls.addStretch()
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        self.run = QPushButton("Run tests", objectName="primary")
        self.run.clicked.connect(self.begin)
        controls.addWidget(self.close_btn)
        controls.addWidget(self.run)
        layout.addLayout(controls)
        self.progress.connect(lambda i, text: self.table.topLevelItem(i).setText(4, text))
        self.result.connect(self.record)

    def begin(self):
        if self.scores:
            self.accept()
            return
        if not self.parent().prepare_tuning():
            return
        self.running = True
        self.close_btn.setText("Cancel")
        self.run.setEnabled(False)
        self.note.setText("Testing temporary configurations. Saved settings are unchanged.")
        self.worker.run(self.compare, self.finished_trials)

    def reject(self):
        if self.running:
            self.note.setText("Stopping the test server…")
            self.trials.cancel()
        else:
            super().reject()

    def compare(self):
        for i, (_, edits, cfg) in enumerate(self.plans):
            if self.trials.cancelled.is_set():
                return
            pool = edits.get("--ram-experts-mib")
            if pool and psutil.virtual_memory().available < (int(pool) + 4096) * 1024**2:
                self.progress.emit(i, "Skipped · low RAM")
                continue
            self.progress.emit(i, "Loading")
            try:
                result = self.trials.measure(cfg, self.root, lambda msg: self.progress.emit(i, msg))
            except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError) as e:
                result = e
            self.result.emit(i, result)

    def record(self, i, result):
        row = self.table.topLevelItem(i)
        if isinstance(result, Exception):
            row.setText(4, "Failed")
            row.setToolTip(4, str(result))
            return
        samples, offered, accepted = result
        for col in (1, 2):
            rates = [s[col - 1] for s in samples]
            row.setText(col, f"{median(rates):,.1f}")
            row.setToolTip(col, " · ".join(f"{v:,.1f}" for v in rates))
        row.setText(3, f"{accepted}/{offered}" if offered else "—")
        row.setText(4, "Done")
        self.scores[i] = median(s[1] for s in samples)

    def finished_trials(self, error):
        self.running = False
        self.parent().restore_tuning()
        if self.trials.cancelled.is_set():
            self.reject()
            return
        self.close_btn.setText("Close")
        if error or not self.scores:
            self.note.setText(str(error) if error else "No completed tests. Hover over Failed for details.")
            return
        self.best = max(self.scores, key=self.scores.get)
        self.table.setCurrentItem(self.table.topLevelItem(self.best))
        name = self.plans[self.best][0]
        self.note.setText(f"{name} had the fastest median generation. Hover over a rate for individual runs.")
        self.run.setText("Preview fastest")
        self.run.setEnabled(bool(self.best))
