"""Connect the running model to local apps without changing their default model."""
import http.client
import json
import os
import re
import tempfile
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTabBar,
    QVBoxLayout,
)


def config_path(app):
    if app == "Hermes":
        return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser() / "config.yaml"
    root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "opencode"
    return root / ("opencode.jsonc" if (root / "opencode.jsonc").exists() else "opencode.json")


def provider(app, port, model, protected, discover):
    url = f"http://127.0.0.1:{port}/v1"
    name = f"polystudio-{port}"
    env = f"POLYSTUDIO_{port}_API_KEY"
    entry = {"name": f"PolyStudio ({port})"}
    if app == "OpenCode":
        entry["package"] = "@opencode/ai/providers/openai-compatible"
        entry["settings"] = {"baseURL": url, "apiKey": f"{{env:{env}}}" if protected else "local"}
        if discover:
            entry["discovery"] = {"format": "openai"}
        else:
            entry["models"] = {model: {}}
    else:
        entry.update(base_url=url, discover_models=discover)
        if protected:
            entry["key_env"] = env
        if not discover:
            entry["model"] = model
    return name, entry


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate config keys. Use manual setup.")
    return result


def jsonc(text):
    # Keep offsets intact so inserting a key preserves comments and formatting.
    def blank(m):
        return m[0] if m[0].startswith('"') else " " * len(m[0])

    string = r'"(?:[^"\\]|\\.)*"'
    clean = re.sub(string + r"|//[^\r\n]*|/\*.*?\*/", blank, text, flags=re.DOTALL)
    clean = re.sub(string + r"|,(?=\s*[}\]])", blank, clean)
    return json.loads(clean, object_pairs_hook=unique), clean


def merge(text, app, name, entry):
    """Insert one provider, then validate the entire result against the intended change."""
    is_yaml = app == "Hermes"
    if is_yaml:
        try:
            import yaml
        except ImportError:
            raise ValueError("Install PyYAML for automatic Hermes setup, or copy the settings below.") from None
        try:
            config = yaml.safe_load(text)
            root = yaml.compose(text, Loader=yaml.SafeLoader)
        except yaml.YAMLError:
            raise ValueError("Couldn’t read this YAML file. Check it before adding a provider.") from None
        if root is None:
            config = {}
    else:
        if not text.strip():
            text = '{\n  "$schema": "https://opencode.ai/config.json"\n}\n'
        config, clean = jsonc(text)
    if not isinstance(config, dict) or not isinstance(config.get("providers", {}), dict):
        raise TypeError("Expected a providers mapping. Use manual setup.")
    providers = config.get("providers", {})
    if name in providers:
        if providers[name] == entry:
            return None
        raise ValueError(f"{name} already has different settings. Review it in the config file.")
    inside = "providers" in config
    addition = {name: entry} if inside else {"providers": {name: entry}}
    expected = {**config, "providers": {**providers, name: entry}}
    if is_yaml:
        node = root
        if inside:
            nodes = [v for k, v in root.value if k.value == "providers"]
            if len(nodes) != 1:
                raise ValueError("Ambiguous providers section. Use manual setup.")
            node = nodes[0]
        if node and node.flow_style:
            pos = node.start_mark.index + 1
            insert = json.dumps(addition)[1:-1] + (", " if node.value else "")
        else:
            pos = node.start_mark.index if node else len(text)
            indent = " " * (node.start_mark.column if node else 0)
            insert = yaml.safe_dump(addition, sort_keys=False).replace("\n", "\n" + indent)
            if not node and text and not text.endswith("\n"):
                insert = "\n" + insert
        updated = text[:pos] + insert + text[pos:]
        try:
            parsed = yaml.safe_load(updated)
        except yaml.YAMLError:
            raise ValueError("Couldn’t safely insert a provider. Use manual setup.") from None
    else:
        match = re.search(r'"providers"\s*:\s*\{' if inside else r"\{", clean)
        if not match:
            raise ValueError("Couldn’t locate the providers section. Use manual setup.")
        pos = match.end()
        indent = "  " if inside else ""
        insert = json.dumps(addition, indent=2)[1:-1].rstrip().replace("\n", "\n" + indent)
        insert += "," if (providers if inside else config) else "\n" + indent
        updated = text[:pos] + insert + text[pos:]
        parsed, _ = jsonc(updated)
    if parsed != expected:
        raise ValueError("Couldn’t preserve the other settings. Use manual setup.")
    return updated


def read(path):
    if path.is_symlink():
        raise ValueError("This config is a symbolic link. Use manual setup.")
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def replace(path, before, after):
    changed = "The config changed. Reopen Connect to apps to review it."
    if after is None:
        if read(path) != before:
            raise ValueError(changed)
        path.unlink()
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(after)
        if read(path) != before:
            raise ValueError(changed)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def register(path, app, name, entry):
    before = read(path)
    text = (before or b"").decode("utf-8-sig")
    updated = merge(text, app, name, entry)
    if updated is None:
        return None
    if "\r\n" in text:
        updated = updated.replace("\r\n", "\n").replace("\n", "\r\n")
    after = updated.encode("utf-8-sig" if before and before.startswith(b"\xef\xbb\xbf") else "utf-8")
    if before is not None:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".polystudio-", suffix=".bak",
                                         delete=False) as backup:
            backup.write(before)
    replace(path, before, after)
    return after, before


def request(server, body=None):
    headers = {"Content-Type": "application/json"}
    if server.get("key"):
        headers["Authorization"] = "Bearer " + server["key"]
    conn = http.client.HTTPConnection("127.0.0.1", server["port"], timeout=120 if body else 3)
    try:
        if body:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        else:
            conn.request("GET", "/v1/models", headers=headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}")
            return json.load(response)
    finally:
        conn.close()


def check_model(server):
    def ask(prompt, **options):
        body = {"model": server["health"]["model"], "messages": [{"role": "user", "content": prompt}],
                "stream": False, "max_tokens": 96, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}, **options}
        return request(server, body)["choices"][0]

    try:
        choice = ask("Reply with OK.")
        if (choice["message"].get("content") or "").strip():
            chat = "Chat worked."
        elif choice.get("finish_reason") == "length":
            chat = "Chat hit the test token limit before replying."
        else:
            chat = "Chat returned no text."
    except TimeoutError:
        return "Chat timed out after two minutes. Try again when the server is idle."
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return "Chat failed. Check the server log and try again."
    tool = {"type": "function", "function": {"name": "ping", "description": "Test the connection.",
                                             "parameters": {"type": "object", "properties": {}}}}
    try:
        choice = ask("Call the ping tool once.", tools=[tool])
        if choice.get("finish_reason") == "length" and not choice["message"].get("tool_calls"):
            return chat + " The tool request hit the test token limit."
        call = choice["message"]["tool_calls"][0]["function"]
        if call["name"] == "ping" and json.loads(call["arguments"]) == {}:
            return chat + " The sample tool call worked."
    except TimeoutError:
        return chat + " The tool request timed out."
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, IndexError, AttributeError):
        pass
    return chat + " The sample tool call failed."


def label(text="", style=""):
    w = QLabel(text, objectName=style, wordWrap=True, textFormat=Qt.TextFormat.PlainText)
    w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return w


class Connections(QDialog):
    def __init__(self, manager):
        super().__init__(manager)
        self.setWindowTitle("Connect to apps")
        self.manager = manager
        self.server = server = manager.srv
        self.port = server["port"]
        self.model = server["health"]["model"]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.protected = bool(server.get("key"))
        self.undo = {}
        self.paths = {app: config_path(app) for app in ("OpenCode", "Hermes")}
        self.discovered = None
        self.resize(600, 475)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(12)
        layout.addWidget(label("Connect to apps", "modelTitle"))
        layout.addWidget(label(f"{self.model}  ·  {server['runtime']}  ·  This computer", "muted"))
        self.tabs = QTabBar(documentMode=True, expanding=False, drawBase=False)
        for title in ("OpenCode / OpenChamber", "Hermes", "Continue", "Other apps"):
            self.tabs.addTab(title)
        layout.addWidget(self.tabs)
        self.info = label()
        self.details = label()
        self.fixed = QCheckBox("List this model explicitly (older OpenCode versions)")
        self.note = label(style="muted")
        for w in (self.info, self.details, self.fixed, self.note):
            layout.addWidget(w)
        actions = QHBoxLayout()
        self.add = QPushButton(objectName="primary", autoDefault=False)
        self.copy = QPushButton("Copy settings")
        self.show_code = QPushButton("View provider entry", checkable=True, objectName="linkbtn")
        self.show_code.setToolTip("For manual setup, paste this entry inside the providers section.")
        for w in (self.add, self.copy, self.show_code):
            actions.addWidget(w)
        actions.addStretch()
        layout.addLayout(actions)
        self.code = QPlainTextEdit(readOnly=True, minimumHeight=130, accessibleName="Connection settings")
        self.code.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        layout.addWidget(self.code, 1)
        layout.addStretch()
        footer = QHBoxLayout()
        self.test = QPushButton("Test model")
        self.result = label("Sends a short chat and a sample tool request.", "muted")
        close = QPushButton("Close", default=True)
        footer.addWidget(self.test)
        footer.addWidget(self.result, 1)
        footer.addWidget(close)
        layout.addLayout(footer)
        close.clicked.connect(self.accept)
        self.add.clicked.connect(self.apply)
        self.copy.clicked.connect(self.copy_settings)
        self.test.clicked.connect(self.test_model)
        self.show_code.toggled.connect(self.code.setVisible)
        self.fixed.toggled.connect(self.render)
        self.tabs.currentChanged.connect(self.render)
        self.render()
        manager.background.run(lambda: request(server), self.inventory)

    def inventory(self, result):
        if not self.isVisible():
            return
        data = result.get("data") if isinstance(result, dict) else None
        self.discovered = isinstance(data, list) and any(isinstance(m, dict) and m.get("id") == self.model for m in data)
        self.render()

    def render(self):
        self.app = app = self.tabs.tabText(self.tabs.currentIndex()).split(" / ")[0]
        automatic = app in self.paths
        discover = self.discovered and not (app == "OpenCode" and self.fixed.isChecked())
        self.copy.setText("Copy settings")
        self.add.setVisible(automatic)
        self.fixed.setVisible(app == "OpenCode" and bool(self.discovered))
        self.show_code.setVisible(automatic)
        key = f"POLYSTUDIO_{self.port}_API_KEY"
        auth = f"\nSet {key} in {app}’s environment. Studio never copies the key." if self.protected else ""
        if automatic:
            self.path = self.paths[app]
            self.name, self.entry = provider(app, self.port, self.model, self.protected, discover)
            saved = app in self.undo
            self.fixed.setEnabled(not saved)
            self.add.setText("Undo addition" if saved else f"Add to {app}")
            self.add.setEnabled(saved or self.discovered is not None)
            mode = "Discover models from this server" if discover else f"Use model ID: {self.model}"
            if self.discovered is None:
                mode = "Checking the server’s model list…"
            if saved:
                self.info.setText(f"PolyStudio added to {app}.")
            else:
                self.info.setText("One provider for OpenCode and OpenChamber on this computer." if app == "OpenCode"
                                  else "Add PolyStudio to this Hermes profile.")
            self.details.setText(f"Config file:  {self.path}\nProvider:  {self.entry['name']}\nServer:  {self.url}\n{mode}")
            action = "Backs up this file and adds one provider." if self.path.exists() else "Creates this config file."
            self.note.setText((self.instructions() if saved else action + " Your default model stays the same.") + auth)
            if app == "OpenCode":
                snippet = json.dumps({self.name: self.entry}, indent=2)[1:-1].strip()
            else:
                snippet = self.name + ": " + json.dumps(self.entry)
        elif app == "Continue":
            self.info.setText("Append this entry to the models list in ~/.continue/config.yaml.")
            self.details.setText("Save the file, then choose PolyStudio in Continue’s model picker.")
            self.note.setText("Replace YOUR_API_KEY in Continue with your server key." if self.protected else "")
            snippet = (f"  - name: PolyStudio\n    provider: openai\n    model: {json.dumps(self.model)}\n"
                       f"    apiBase: {self.url}\n    apiKey: {'YOUR_API_KEY' if self.protected else 'local'}\n"
                       "    useResponsesApi: false")
        else:
            self.info.setText("Choose OpenAI-compatible in your app’s provider settings.")
            self.details.setText("Choose Chat Completions if the app asks which API to use.")
            self.note.setText("Enter the server key in your app." if self.protected else
                              "No key required. Use “local” if your app asks for one.")
            snippet = f"Base URL: {self.url}\nModel ID: {self.model}" + ("" if self.protected else "\nAPI key: local")
        self.copy.setEnabled(not automatic or self.add.isEnabled())
        self.code.setPlainText(snippet)
        self.code.setVisible(not automatic or self.show_code.isChecked())

    def instructions(self):
        where = "OpenChamber’s model picker or /models in OpenCode" if self.app == "OpenCode" else "/model in Hermes"
        return f"Select {self.entry['name']} in {where}. The list may take time to refresh."

    def apply(self):
        try:
            if self.app in self.undo:
                replace(self.path, *self.undo[self.app])
                del self.undo[self.app]
                self.render()
                return
            change = register(self.path, self.app, self.name, self.entry)
            if change is None:
                self.info.setText("PolyStudio is already configured.")
                self.note.setText(self.instructions() + (f"\nSet POLYSTUDIO_{self.port}_API_KEY in {self.app}’s environment."
                                                         if self.protected else ""))
            else:
                self.undo[self.app] = change
                self.render()
        except (OSError, ValueError, TypeError, RecursionError) as error:
            self.note.setText(f"Couldn’t change the config. {error}")

    def copy_settings(self):
        QApplication.clipboard().setText(self.code.toPlainText())
        self.copy.setText("Copied")

    def test_model(self):
        self.test.setEnabled(False)
        self.result.setText("Testing chat and tool calling…")

        def done(result):
            if self.isVisible():
                self.test.setEnabled(True)
                self.result.setText(result if isinstance(result, str) else "Test failed. Check the server log.")

        self.manager.background.run(lambda: check_model(self.server), done)
