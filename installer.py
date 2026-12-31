"""PolyStrata setup and shared GGUF discovery and downloads."""
import functools
import hashlib
import html
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import llamacpp
import psutil
import strata
from PyQt6.QtCore import QEvent, QObject, QProcess, QProcessEnvironment, QSettings, QStandardPaths, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QDesktopServices, QFont, QTextBlockFormat, QTextCharFormat, QTextCursor, \
    QTextDocument, QTextFormat, QTextFrameFormat, QTextLength, QTextTable
from PyQt6.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                             QListWidgetItem, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
                             QSizePolicy, QSplitter, QTextBrowser,
                             QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from look import ACCENT, AMBER, GREEN, GREY, RED, ModelList, icon

WINDOWS = sys.platform == "win32"
STANDALONE = {r.NAME.lower(): r for r in (llamacpp, strata)}
REPO = "https://github.com/simplexai-labs/PolyStrata.git"
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}   # a console program would flash one
POLY_SETTINGS = (Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "PolyStrata" if WINDOWS else
                 Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "polystrata") / "settings.json"
FIT_COLOUR = {"fits": GREEN}                         # anything else ("may run slower", ...) is amber
HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
GUIDES = REPO.removesuffix(".git") + "/blob/main/docs/models"
GGUF_QUANT = re.compile(r"(?<![A-Za-z0-9])(?:UD-)?(?:I?Q\d\w*|[BM]?F(?:16|32)|MXFP4\w*|NVFP4\w*)", re.I)
FEATURED = {
    "ggml-org/Muse-Glimmer-1.5-30B-GGUF": "Muse Glimmer 1.5 · 30B",
    "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF": "Mistral 5 Nano · 95B",
    "ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF": "Mistral 5 Flash · 422B",
}

# GGUF for llama.cpp, native DFlash2 weights for strata-poly. Qwen needs both files together.
DFLASH = {
    "glimmer-1.5-30b": ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "2f2d818a542e31d00203291df69713c8fbbf11bf", [
        ("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", 1883987232,
         "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9")]),
    "qwen4-dflash2": ("RadixArk/Qwen4-35B-A3B-Dflash2", "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7", [
        ("model.safetensors", 790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
        ("config.json", 2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f")]),
    "inkling-2-mini": ("strata-engine/Inkling-2-Mini-DFlash2", "04ecd36faef74e696f0a7b6b3c119264442a6234", [
        ("Inkling-2-Mini-DFlash2-mix.safetensors", 551600700,
         "cf7dbb08560dfd99544af0cdbab2915406fc571f516b19aff0fe113b9458d387")]),
}


def is_install(root):
    return (Path(root) / "terminal" / "serve" / "server.py").is_file()


def optional_gguf(path):
    """Drafters, projectors and other helpers that llama.cpp loads as extra files, not as the model itself."""
    low, name = path.lower(), Path(path).name.lower()
    return ("-ple-" in low or ":" in path or "\\" in path
            or any(t in name for t in ("mmproj", "projector", "imatrix", "dflash"))
            or name.startswith(("mtp-", "dspark-", "draft-")) or "-draft-" in name or name.endswith("-draft.gguf"))


def free_gb(path):
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def venv_python(root):
    """The Python of PolyStrata's own environment."""
    return Path(root) / "terminal" / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")


def setup_command(root, *args):
    """PolyStrata's setup as (program, args). On Windows START-HERE.bat only until it has made the Python environment:
    after that setup.py directly, as the .bat runs it, which keeps cmd.exe from re-quoting paths with spaces."""
    if not WINDOWS:
        return str(Path(root) / "setup.sh"), list(args)
    if venv_python(root).exists():
        return str(venv_python(root)), [str(Path(root) / "terminal" / "setup.py"), *args]
    return "cmd.exe", ["/c", str(Path(root) / "START-HERE.bat"), *args]


def interrupt(pid):
    """Ctrl+C to process `pid` and the processes it started (setup's downloads and compilers; the server's own clean
    stop). On Windows by attaching a helper to the console the process runs in, as PolyStrata's own tests do."""
    if not WINDOWS:
        os.killpg(os.getpgid(pid), signal.SIGINT)
        return
    code = ("import ctypes, sys, time; k = ctypes.windll.kernel32; k.FreeConsole()\n"
            "if not k.AttachConsole(int(sys.argv[1])): sys.exit(1)\n"
            "k.SetConsoleCtrlHandler(None, 1); k.GenerateConsoleCtrlEvent(0, 0); time.sleep(1.5)")
    if subprocess.run([sys.executable, "-c", code, str(pid)], creationflags=subprocess.DETACHED_PROCESS,
                      timeout=30).returncode:
        raise OSError(f"could not reach process {pid}'s console")


def install_command(*packages):
    """The command that installs packages named the Debian way (git, python3-venv)."""
    if WINDOWS:
        return "winget install -e --id Git.Git"         # git is all an install needs there: START-HERE.bat brings Python
    if sys.platform == "darwin":
        return "xcode-select --install"                 # git and the compiler setup builds the Mac engine with
    os_release = Path("/etc/os-release").read_text() if Path("/etc/os-release").exists() else ""
    ids = " ".join(re.findall(r"^(?:ID|ID_LIKE)=\"?([^\"\n]+)", os_release, re.M))
    for key, cmd, names in (("debian ubuntu", "sudo apt install", {}),
                            ("fedora rhel", "sudo dnf install", {"python3-venv": "python3"}),
                            ("arch", "sudo pacman -S", {"python3-venv": "python"}),
                            ("suse", "sudo zypper install", {"python3-venv": "python3"})):
        if any(k in ids.split() or k in ids for k in key.split()):
            return f"{cmd} " + " ".join(names.get(p, p) for p in packages)
    return "install " + " and ".join(packages) + " with your package manager"


def missing_tools():
    """What the machine lacks for an install, as (problem, command) pairs."""
    need = []
    if not shutil.which("git"):
        need.append(("git", "git"))
    ok = sys.platform != "linux" or (shutil.which("python3") and subprocess.run(   # elsewhere setup brings its own Python
        ["python3", "-c", "import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 10))"], capture_output=True).returncode == 0)
    if not ok:
        need.append(("Python 3.10 or newer with venv", "python3-venv"))
    return [(f"{', '.join(n for n, _ in need)} {'is' if len(need) == 1 else 'are'} missing.",
             install_command(*(p for _, p in need)))] if need else []


def graphics_cards():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, **NO_WINDOW).stdout
        cards = [f"{n.strip()}, {int(m) / 1024:.0f} GB" for n, m in (l.rsplit(",", 1) for l in out.splitlines() if "," in l)]
        if cards:
            return cards
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if WINDOWS or (sys.platform == "darwin" and strata.target()):
        cmd = (["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"] if not WINDOWS else
               ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"])
        try:
            names = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=10,
                                   check=True, **NO_WINDOW).stdout.strip()
            if names:
                return names.splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    cards = []
    for device in Path("/sys/class/drm").glob("card[0-9]/device"):
        try:
            vendor = (device / "vendor").read_text().strip()
            if vendor == "0x1002":
                gb = int((device / "mem_info_vram_total").read_text()) / 2**30
                cards.append(f"AMD Radeon, {gb:.0f} GB" if gb >= 2 else "AMD Radeon")
            elif vendor == "0x8086":
                cards.append("Intel graphics")
        except (OSError, ValueError):
            continue
    return cards


def ram_gb():
    return psutil.virtual_memory().total / 2**30


MANAGED_SETTINGS = POLY_SETTINGS.with_name("studio-managed.json")


def managed_root():
    saved = QSettings("polystrata", "manager").value("managedRoot")
    return Path(saved) if saved else None


def data_dir(root):
    """Prefer the existing installation's data folder for both copies."""
    for settings in (POLY_SETTINGS, MANAGED_SETTINGS):
        try:
            return Path(json.loads(settings.read_text())["data_dir"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    legacy = Path(root).parent / "PolyStrata-data"
    return legacy if legacy.exists() else Path.home() / "PolyStudio" / "models"


def mcp_call(root, tool, args=None):
    """One tool call to PolyStrata's MCP server over stdin/stdout."""
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "polystudio", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool, "arguments": args or {}}}]
    script = Path(root) / "terminal" / "tools" / "strata_mcp.py"
    env = dict(os.environ)
    if Path(root) == managed_root():
        env["STRATA_SETTINGS_FILE"] = str(MANAGED_SETTINGS)
    out = subprocess.run([sys.executable, str(script)], input="".join(json.dumps(m) + "\n" for m in msgs), env=env,
                         capture_output=True, text=True, timeout=120, **NO_WINDOW).stdout
    for line in out.splitlines():
        m = json.loads(line)
        if m.get("id") == 2:
            r = m.get("result") or {}
            if r.get("isError") or "error" in m:
                raise RuntimeError(json.dumps(m.get("error") or r)[:300])
            return r.get("structuredContent") or json.loads(r["content"][0]["text"])
    raise RuntimeError("PolyStrata's model list didn't answer")


# From setup's own tables: each family's Hugging Face repo, licence and guide page, and the families the MCP server
# doesn't list yet (Qwen4)
SETUP_TABLES = r"""
import json, re, setup as S
from pathlib import Path
docs = {p.stem for p in Path("../docs/models").glob("*.md") if "." not in p.stem}
out = {}
for table in ("FAMILIES", "OWN_PATH_FAMILIES", "HY4_FAMILIES", "QWEN4_FAMILIES"):
    for f, d in getattr(S, table, {}).items():
        sizes = {}
        models = d.get("models") or {m: v for m, v in getattr(S, "MODELS", {}).items()
                                     if f in v.get("families", ("qwen", "swift"))}
        for m, v in models.items():
            url = v.get("hf") or d.get("hf", "")
            if d.get("hy4"):
                url = getattr(S.hy4_family, "TOKENIZER_HF_BASE", url)
            repo = re.search(r"/([^/]+/[^/]+)/resolve/", url)
            lic = re.search(r"https?://[^\s,;)]+", v.get("license") or d.get("license", ""))
            name = v.get("file") or d.get("file", "")
            sizes[m] = {"repo": v.get("repo") or (repo and repo[1]), "license": lic and lic[0],
                        "filename": Path(name.format(q=v.get("quant", m), i=1)).name if name else ""}
        doc = next((x for x in (f, f.split("-")[0], f.rstrip("0123456789")) if x in docs), None)
        if not doc and "Qwen3.8" in d["title"] + d.get("by", ""):
            doc = "qwen38"
        out[f] = {"sizes": sizes, "doc": doc, "shard2": d.get("shard2_file")}
        if table == "QWEN4_FAMILIES":
            out[f]["extra"] = {"title": d["title"], "about": d.get("about", ""), "by": d.get("by"), "vision": d.get("vision"),
                               "file": d.get("file", ""), "models": {m: {k: v.get(k) for k in ("about", "download_gb", "ram_gb")}
                                                                      for m, v in d["models"].items()}}
try:
    from tools import strata_inspect as inspector
    archs = {inspector.ARCH, *inspector.POLY_ARCHS, *inspector.PREVIEW_ARCHS}
    for names in getattr(S, "POLY_GGUF_ARCHS", {}).values():
        archs.update(names)
    out["_architectures"] = sorted(archs)
except (ImportError, AttributeError):
    pass
print(json.dumps(out))
"""


def catalog(root, installed_files):
    """Every family and size setup offers, with what fits this machine, setup's recommendation and each family's links."""
    term = Path(root) / "terminal"
    cat = mcp_call(root, "strata_models")
    known = {f["family"] for f in cat["families"]}
    ram = (cat.get("this_pc") or {}).get("ram_gb") or ram_gb()
    try:
        out = subprocess.run([sys.executable, "-c", SETUP_TABLES], cwd=term, capture_output=True, text=True, timeout=60,
                             **NO_WINDOW).stdout
        tables = json.loads(out or "{}")
    except (OSError, ValueError, subprocess.SubprocessError):
        tables = {}
    cat["architectures"] = tables.pop("_architectures", [])
    for f, t in tables.items():
        d = t.get("extra")
        if not d or f in known:
            continue
        cat["families"].append({
            "family": f, "title": d["title"], "about": d["about"], "by": d["by"], "experimental": True,
            "images": bool(d["vision"]),
            "sizes": [{"model": m, "about": v["about"], "download_gb": v["download_gb"], "ram_needed_gb": v["ram_gb"],
                       "on_this_pc": "fits" if (v["ram_gb"] or 0) <= ram else "may run slower",
                       "installed": d["file"].format(q=m, i=1) in installed_files} for m, v in d["models"].items()]})
    for f in cat["families"]:
        t = tables.get(f["family"], {})
        for size in f["sizes"]:
            size.update(t.get("sizes", {}).get(size["model"], {}))
        f["repo"] = next((s["repo"] for s in f["sizes"] if s.get("repo")), None)
        f["shard2"] = t.get("shard2")
        f["guide"] = f"{GUIDES}/{t['doc']}.md" if t.get("doc") else None
    return cat


def hf_json(path):
    req = urllib.request.Request(HF + path, headers={"User-Agent": "PolyStudio"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def search_models(query):
    params = urllib.parse.urlencode({"search": query, "filter": "gguf", "sort": "downloads", "direction": -1,
                                     "limit": 50, "expand[]": ["gguf", "downloads"]}, doseq=True)
    models = hf_json("/api/models?" + params)
    if not isinstance(models, list):
        raise ValueError("Unexpected response from Hugging Face.")
    return models


def norm(name):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\(.*?\)", "", name.lower()))


def sizes_in(name):
    """The parameter counts a name states: "35B-A3B" -> {"35"} (the active count, A3B, isn't one)."""
    return set(re.findall(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)[Bb](?![A-Za-z0-9])", name))


def community_models(families):
    """Uncensored GGUF uploads on Hugging Face (uncensored, abliterated, heretic), most downloaded first, grouped by the
    PolyStrata family they're made from: the name has the family's name and no other parameter count."""
    keys = []
    for f in families:
        own = (f.get("repo") or "").split("/")[-1]
        names = {norm(f["title"]), norm(re.split(r"-(?:GSQ|GGUF|MTP|APEX)", own)[0]) if own else ""} - {""}
        keys += [(k, f["family"], sizes_in(f["title"] + " " + own)) for k in names]
    keys.sort(key=lambda k: -len(k[0]))
    seen, found = set(), {}
    for word in ("uncensored", "abliterated", "heretic"):
        for m in hf_json(f"/api/models?search={word}&filter=gguf&sort=downloads&direction=-1&limit=400"):
            if m["id"] in seen:
                continue
            seen.add(m["id"])
            name = m["id"].split("/")[-1]
            match = next((fam for k, fam, sizes in keys if k in norm(name) and sizes_in(name) <= sizes), None)
            if match:
                found.setdefault(match, []).append({"id": m["id"], "family": match, "downloads": m.get("downloads") or 0})
    return {f: sorted(ms, key=lambda m: -m["downloads"]) for f, ms in found.items()}


@functools.lru_cache(maxsize=32)
def repo_info(repo):
    return hf_json(f"/api/models/{repo}?blobs=true")


@functools.lru_cache(maxsize=16)
def repo_readme(repo):
    req = urllib.request.Request(f"{HF}/{repo}/raw/main/README.md", headers={"User-Agent": "PolyStudio"})
    with urllib.request.urlopen(req, timeout=30) as r:
        md = r.read(2 << 20).decode("utf-8-sig", "replace")
    md = re.sub(r"\A---\s*\n.*?\n---[ \t]*\r?\n", "", md, count=1, flags=re.S)
    # Model cards often start with large image banners and badges.
    md = re.sub(r"<img\b[^>]*>|!\[([^\]]*)\]\([^)]+\)", r"\1", md, flags=re.I)
    md = re.sub(r"<a\b[^>]*>\s*</a>", "", md, flags=re.I)
    md = re.sub(r'<a\b[^>]*href="([^"]+)"[^>]*>(.*?)</a>', r"[\2](\1)", md, flags=re.I)
    md = re.sub(r"(?m)^[ \t]*<li\b[^>]*>", "- ", md, flags=re.I)
    md = re.sub(r"(?m)^[ \t]*(?=<(?:/?(?:a|em|p|div|ul|strong|b|span|center|details|summary|h[1-6]|br|hr)\b))", "", md)
    md = re.sub(r"(?m)^(>\s*)\[!(\w+)\]", lambda m: f"{m[1]}**{m[2].capitalize()}**", md)
    md = re.sub(r"<h([1-6])\b[^>]*>(.*?)</h\1>", lambda m: f"\n{'#' * int(m[1])} {m[2].strip()}\n", md, flags=re.I | re.S)
    md = re.sub(r"<summary\b[^>]*>(.*?)</summary>", r"\n**\1**\n", md, flags=re.I | re.S)
    md = re.sub(r"<hr\b[^>]*>", "\n---\n", md, flags=re.I)
    md = re.sub(r"<br\b[^>]*>", "\n", md, flags=re.I)
    return re.sub(r"</?(?:div|p|ul|li|em|b|strong|span|center|details)\b[^>]*>", "", md, flags=re.I).strip()


class Readme(QTextBrowser):
    def __init__(self, *, height_limit=None):
        super().__init__(openLinks=False)
        self.height_limit = height_limit
        self.anchorClicked.connect(self.follow)
        if height_limit:
            self.document().setDocumentMargin(10)
        else:
            self.setObjectName("readme")
            self.document().setDocumentMargin(2)
            self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(80)
        self.document().documentLayout().documentSizeChanged.connect(self.fit_height)

    def fit_height(self, *_):
        height = max(80, int(self.document().size().height()) + 2)
        self.setFixedHeight(min(height, self.height_limit) if self.height_limit else height)

    def loadResource(self, kind, url):
        return None  # never load embedded resources from an upload

    def note(self, text):
        """A short muted status line in the README's place."""
        self.document().setDefaultFont(QFont(self.font()))
        self.setPlainText(text)
        fmt = QTextCharFormat()
        fmt.setForeground(QColor("#aeb1b2"))
        cursor = QTextCursor(self.document())
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.mergeCharFormat(fmt)

    def show_markdown(self, md, base_url):
        doc = self.document()
        doc.setBaseUrl(QUrl(base_url))
        flags = QTextDocument.MarkdownFeature
        doc.setUndoRedoEnabled(False)
        doc.setMarkdown(md, flags.MarkdownDialectGitHub | flags.MarkdownNoHTML)
        edit = QTextCursor(doc)
        edit.beginEditBlock()  # one relayout for all the styling edits, not one per edit
        self.style(doc)
        edit.endEditBlock()
        self.moveCursor(QTextCursor.MoveOperation.Start)
        self.verticalScrollBar().setValue(0)

    @staticmethod
    def merge(doc, pos, length, fmt):
        cursor = QTextCursor(doc)
        cursor.setPosition(pos)
        cursor.setPosition(pos + length, QTextCursor.MoveMode.KeepAnchor)
        cursor.mergeCharFormat(fmt)

    def style(self, doc):
        """Gives the imported Markdown comfortable rhythm and hierarchy instead of Qt's compressed defaults."""
        base = QFont(self.font())
        base.setPointSizeF(10.5)
        doc.setDefaultFont(base)
        proportional = QTextBlockFormat.LineHeightTypes.ProportionalHeight.value
        headings = {1: (16.0, 8, 10), 2: (13.0, 18, 6), 3: (11.5, 14, 4)}
        link = QTextCharFormat()
        link.setForeground(QColor("#b3aaff"))
        code = QTextCharFormat()
        code.setBackground(QColor("#2b2f31"))
        code.setForeground(QColor("#e8d9c3"))
        code.setFontPointSize(9.5)
        quote = QTextCharFormat()
        quote.setForeground(QColor("#c9c7c1"))
        quote.setFontItalic(True)
        cells = set()
        for frame in doc.rootFrame().childFrames():
            if not isinstance(frame, QTextTable):
                continue
            tf = frame.format()
            tf.setBorder(1)
            tf.setBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
            tf.setBorderBrush(QBrush(QColor("#35383a")))
            tf.setCellPadding(7)
            tf.setCellSpacing(0)
            tf.setTopMargin(6)
            tf.setBottomMargin(12)
            if tf.width().type() == QTextLength.Type.VariableLength:
                tf.setWidth(QTextLength(QTextLength.Type.PercentageLength, 100))
            frame.setFormat(tf)
            for row in range(frame.rows()):
                for col in range(frame.columns()):
                    cell = frame.cellAt(row, col)
                    first, last = cell.firstCursorPosition().block(), cell.lastCursorPosition().block()
                    b = first
                    while b.isValid():
                        cells.add(b.position())
                        if b == last:
                            break
                        b = b.next()
                    if row == 0:
                        cf = cell.format().toTableCellFormat()
                        cf.setBackground(QColor("#26292b"))
                        cell.setFormat(cf)
        fences = set()
        b = doc.begin()
        while b.isValid():
            f = b.blockFormat()
            if f.property(QTextFormat.Property.BlockCodeFence) or f.nonBreakableLines():
                fences.add(b.position())
            b = b.next()
        block_cursor = QTextCursor(doc)
        block = doc.begin()
        while block.isValid():
            fmt = block.blockFormat()
            level = fmt.headingLevel()
            listed = block.textList() is not None
            fenced = bool(fmt.property(QTextFormat.Property.BlockCodeFence)) or fmt.nonBreakableLines()
            fmt.setNonBreakableLines(False)  # wrap long code lines instead of clipping them
            quoted = fmt.property(QTextFormat.Property.BlockQuoteLevel)
            rule = fmt.property(QTextFormat.Property.BlockTrailingHorizontalRulerWidth)
            if block.position() in cells:
                fmt.setTopMargin(0)
                fmt.setBottomMargin(0)
                fmt.setLineHeight(130, proportional)
            elif fenced:
                fmt.setBackground(QColor("#151718"))
                fmt.setLeftMargin(10)
                fmt.setRightMargin(10)
                fmt.setTopMargin(0 if block.previous().isValid() and block.previous().position() in fences else 8)
                fmt.setBottomMargin(0 if block.next().isValid() and block.next().position() in fences else 12)
                fmt.setLineHeight(100, proportional)
            elif level:
                size, top, bottom = headings.get(level, (11.0, 14, 4))
                fmt.setTopMargin(top)
                fmt.setBottomMargin(bottom)
                fmt.setLineHeight(120, proportional)
                heading = QTextCharFormat()
                heading.setFontPointSize(size)
                heading.setFontWeight(QFont.Weight.Bold)
                heading.setForeground(QColor("#faf8f2"))
                if block.length() > 1:
                    self.merge(doc, block.position(), block.length() - 1, heading)
            elif rule:
                fmt.setBackground(QColor("#383a3c"))
                fmt.setTopMargin(12)
                fmt.setBottomMargin(12)
                fmt.setLineHeight(20, QTextBlockFormat.LineHeightTypes.FixedHeight.value)
            elif quoted:
                fmt.setLeftMargin(14)
                fmt.setTopMargin(4)
                fmt.setBottomMargin(4)
                fmt.setLineHeight(145, proportional)
                if block.length() > 1:
                    self.merge(doc, block.position(), block.length() - 1, quote)
            elif listed:
                fmt.setTopMargin(1)
                fmt.setBottomMargin(4)
                fmt.setLineHeight(145, proportional)
            else:
                fmt.setTopMargin(0)
                fmt.setBottomMargin(9)
                fmt.setLineHeight(145, proportional)
            block_cursor.setPosition(block.position())
            block_cursor.setBlockFormat(fmt)
            if not fenced:
                it = block.begin()
                while not it.atEnd():
                    fragment = it.fragment()
                    it += 1
                    char = fragment.charFormat()
                    if char.isAnchor():
                        self.merge(doc, fragment.position(), fragment.length(), link)
                    elif char.fontFixedPitch():
                        self.merge(doc, fragment.position(), fragment.length(), code)
            block = block.next()

    def follow(self, url):
        if url.toString().startswith("#"):
            self.scrollToAnchor(url.fragment())
        else:
            url = self.document().baseUrl().resolved(url)
            if url.scheme() in ("https", "http"):
                QDesktopServices.openUrl(url)


def repo_stats(info):
    gguf = info.get("gguf") or {}
    fields = [gguf.get("architecture")]
    if gguf.get("context_length"):
        fields.append(f"{gguf['context_length']:,} context")
    fields.extend([f"{count(info.get('downloads') or 0)} downloads", f"{count(info.get('likes') or 0)} likes",
                   (info.get("cardData") or {}).get("license"), (info.get("lastModified") or "")[:10]])
    return " · ".join(str(x) for x in fields if x)


def repo_variants(info, shared=None):
    """Group complete GGUFs, keeping draft and vision files out of the model list."""
    variants, drafts, table = {}, [], None
    for f in info.get("siblings", []):
        path = f["rfilename"]
        low = path.lower()
        if any(t in low for t in ("mmproj", "imatrix", "-ple-", "\\", ":")):
            continue
        file = (path, f.get("size") or 0, (f.get("lfs") or {}).get("sha256"))
        if Path(path).name == shared:
            table = file
        elif not low.endswith(".gguf"):
            continue
        elif Path(low).name.startswith(("mtp-", "dspark-")):
            drafts.append(file)
        elif not low.startswith("ngram/") and "dflash" not in low:
            key = re.sub(r"-\d{5}-of-\d{5}$", "", path[:-5])
            if Path(key).name not in ("", ".", ".."):
                variants.setdefault(key, []).append(file)
    for v, files in variants.items():
        files.sort()
        first = files[0][0]
        if table and first.endswith("-00001-of-00002.gguf") and (len(files) == 1 or table[0].endswith(".gguf_file")):
            # Swift also publishes a much larger BF16 shard. Setup uses the shared Q8 table.
            files[1:] = [table]
        elif match := re.search(r"-\d{5}-of-(\d{5})\.gguf$", first, re.I):
            if len(files) != int(match[1]) or any(not p.lower().endswith(f"-{i:05d}-of-{match[1]}.gguf")
                                                  for i, (p, _, _) in enumerate(files, 1)):
                continue
        if draft := pick_draft(drafts, v):
            files.append(draft)
        yield v, files


def repo_title(name):
    return re.sub(r"[-_]GGUF$", "", name, flags=re.I)


def count(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K" if n >= 1e3 else str(n)


def quant_name(variant):
    name = Path(variant).name
    m = GGUF_QUANT.search(name) or re.search(r"(?:APEX-|Gyro-).*", name, re.I)
    return name[m.start():] if m else name


def pick_draft(drafts, variant):
    """The draft sidecar setup would take: one of the model's own quantization, else Q8_0, else the smallest."""
    q = quant_name(variant).lower()
    return next((d for d in drafts if q in d[0].lower()), None) or \
        next((d for d in drafts if "q8_0" in d[0].lower()), None) or min(drafts, key=lambda d: d[1], default=None)


def local_name(path, files):
    # GSQ publishes one shared table. Setup looks for it under the name of the second shard.
    if path.startswith("ngram/") and files[0][0].endswith("-00001-of-00002.gguf"):
        return Path(files[0][0]).name.replace("-00001-of-", "-00002-of-")
    return Path(path).name


def download(repo, files, folder, emit, stopped, rev="main", *, verify_existing=False):
    """Downloads files into folder as .part files (a rerun continues them), checks each one's sha256, then renames it."""
    folder.mkdir(parents=True, exist_ok=True)
    total, done, label, last = sum(f[1] for f in files), 0, repo.split("/")[-1], 0
    for path, size, sha in files:
        dest = folder / local_name(path, files)
        cached = dest.exists() and dest.stat().st_size == size
        if cached and not (sha and verify_existing):
            done += size
            continue
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        if not cached and (not size or have < size):
            req = urllib.request.Request(f"{HF}/{repo}/resolve/{rev}/{urllib.parse.quote(path)}",
                                         headers={"User-Agent": "PolyStudio", **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as out:
                have = have if r.status == 206 else 0
                while chunk := r.read(1 << 20):
                    if stopped():
                        raise InterruptedError("stopped")
                    out.write(chunk)
                    have += len(chunk)
                    if time.time() - last > 0.5:
                        last = time.time()
                        emit({"event": "progress", "label": label, "done_bytes": done + have, "total_bytes": total})
        if sha:
            emit({"event": "ok", "message": f"Checking {dest.name}…"})
            h = hashlib.sha256()
            with open(dest if cached else part, "rb") as f:
                while chunk := f.read(1 << 24):
                    if stopped():
                        raise InterruptedError("stopped")
                    h.update(chunk)
            if h.hexdigest() != sha:
                if cached:
                    raise ValueError(f"Checksum mismatch. Move {dest} aside and retry.")
                part.unlink()
                raise ValueError(f"{dest.name} arrived damaged (its checksum is wrong). Download it again.")
        if not cached:
            part.replace(dest)
        done += size


class Background(QObject):
    """Runs a function in a thread and hands its result (or the exception it raised) to a callback on the UI thread."""
    ready = pyqtSignal(object, object)

    def __init__(self):
        super().__init__()
        self.ready.connect(self.deliver)

    def deliver(self, then, result):
        then(result)

    def run(self, fn, then):
        def work():
            try:
                result = fn()
            except Exception as e:                      # handed to the callback, which shows it
                result = e
            self.ready.emit(then, result)
        threading.Thread(target=work, daemon=True).start()


def stop_process(proc):
    """Ctrl+C for setup and everything it runs (compilers, downloads): it says "stopped" and a rerun continues."""
    if proc and proc.state() != QProcess.ProcessState.NotRunning:
        try:
            interrupt(proc.processId())                  # setup runs in its own group (start_setup, below)
        except (OSError, subprocess.SubprocessError):
            proc.kill()


def start_setup(proc, root, *args, env=None):
    """Starts setup in `proc` in a process group of its own, so that Ctrl+C (interrupt) reaches only setup's processes.
    Windows: this app has no console (main), so Qt gives setup a hidden console of its own. env: variables to add."""
    managed = Path(root) == managed_root()
    if managed:
        # Setup otherwise gathers files from other installations and rewrites their configs.
        env = {**(env or {}), "STRATA_SETTINGS_FILE": str(MANAGED_SETTINGS)}
    if "--data-dir" not in args and (managed or MANAGED_SETTINGS.exists()):
        args = (*args, "--data-dir", str(data_dir(root)))
    program, args = setup_command(root, *args)
    if env:
        e = QProcessEnvironment.systemEnvironment()
        for k, v in env.items():
            e.insert(k, v)
        proc.setProcessEnvironment(e)
    proc.setWorkingDirectory(str(Path(root) / "terminal"))
    start_group(proc, program, args)


def start_group(proc, program, args):
    if hasattr(proc, "setUnixProcessParameters"):
        proc.setUnixProcessParameters(QProcess.UnixProcessFlag.CreateNewSession)
    elif not WINDOWS:                                   # Qt before 6.6 (Debian 12, Ubuntu 22.04)
        program, args = "setsid", [program, *args]
    proc.start(program, args)
    proc.closeWriteChannel()                            # a question setup might ask gets end-of-input, never hangs


class SetupRun(QWidget):
    """A setup.sh run with --output jsonl: its step, download progress, last message and a Stop button."""
    finished = pyqtSignal(int, object)                  # exit code, the run config setup wrote (or None)
    progress = pyqtSignal(object)                       # download progress, from its thread

    def __init__(self, log, name=""):
        super().__init__()
        self.log, self.proc, self.last, self.fetching, self.stopping = log, None, None, False, False
        self.strata_build = self.config = None
        self.name = name
        self.background = Background()
        self.progress.connect(self.handle)
        self.step = QLabel(objectName="status")
        self.step.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.bar = QProgressBar(maximum=1000, textVisible=False)
        self.bar.setFixedHeight(6)
        self.detail = QLabel(objectName="muted", wordWrap=True)
        self.stop_btn = QPushButton("Stop", objectName="small")
        self.stop_btn.clicked.connect(self.stop)
        top = QHBoxLayout()
        top.addWidget(self.step, 1)
        top.addWidget(self.stop_btn)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addLayout(top)
        lay.addWidget(self.bar)
        lay.addWidget(self.detail)

    def running(self):
        return self.proc is not None or self.fetching

    def set_step(self, text):
        self.step.setText(f"{self.name} · {text}" if self.name else text)

    def stop(self, wait=False):
        self.stopping = True                            # a download stops at its next megabyte
        stop_process(self.proc)
        if wait and self.proc:
            self.proc.waitForFinished(15000)

    def fetch(self, repo, files, folder, root, args, rev="main", env=None, before=None, complete=None, verify_existing=False):
        """Downloads files from a Hugging Face repo first, then runs setup with args (None: no setup). before() runs
        between the two (stopping the model, which keeps running during the download). complete() runs after a
        download with no setup (llama.cpp registers the downloaded model) and returns the finished config."""
        self.result, self.config, self.fetching, self.stopping, self.before, self.complete = None, None, True, False, before, complete
        self.set_step("Downloading from Hugging Face…")
        self.detail.setText("")
        self.bar.setRange(0, 0)
        self.stop_btn.show()
        self.show()
        if files:
            self.log.appendPlainText(f"Downloading {', '.join(f[0] for f in files)} from {HF}/{repo} to {folder}\n")

        def work():
            download(repo, files, folder, self.progress.emit, lambda: self.stopping, rev, verify_existing=verify_existing)
            return root, args, env
        self.background.run(work, self.fetched)

    def fetched(self, result):
        self.fetching = False
        if isinstance(result, Exception):
            self.result = {"kind": "interrupted"} if self.stopping else {"message": f"The download failed: {result}"}
            self.log.appendPlainText(f"Download: {result}")
            return self.ended(1, None)
        if self.stopping:
            return self.ended(1, None)
        if result[1] is None:
            if not self.complete:
                return self.ended(0, None)
            self.fetching = True
            self.stop_btn.hide()
            self.detail.clear()
            self.bar.setRange(0, 0)
            self.set_step("Checking and adding the model…")
            return self.background.run(self.complete, self.registered)
        if self.before:
            self.before()
        self.start(*result)

    def registered(self, config):
        self.fetching = False
        if isinstance(config, Exception):
            self.result = {"message": f"Files kept on disk. {config}"}
            self.log.appendPlainText(f"Add model: {config}")
            return self.ended(1, None)
        self.config = config
        self.ended(0, config)

    def start(self, root, args, env=None):
        self.begin("Starting setup…", f"$ ./setup.sh {' '.join(args)}")
        start_setup(self.proc, root, *args, "--output", "jsonl", env=env)

    def install_strata(self, exe, family, model, folder):
        self.strata_build = dict(family=family, model=model)
        program, *args = strata.cli(exe, "install", "--", "--yes", "--no-start", "--output", "jsonl",
                                    "--family", family, "--model", model, "--data-dir", str(folder),
                                    "--vision", "no", "--context", "8192")
        self.begin("Starting Strata setup…", f"Installing {family} {model} with Strata in {folder}")
        start_group(self.proc, program, args)

    def update_strata(self, exe, report):
        program, *args = strata.update_args(exe, report)
        self.begin("Updating Strata…", "Updating Strata from its signed release feed")
        self.result = {"message": "Strata did not confirm the update. Check Activity."}
        start_group(self.proc, program, args)

    def begin(self, step, message):
        self.stopping = False
        self.last = None
        self.result, self.config, self.buf = None, None, b""
        self.stop_btn.show()
        self.set_step(step)
        self.detail.setText("")
        self.bar.setRange(0, 0)                         # busy until the first download reports its size
        self.log.appendPlainText(message + "\n")
        self.proc = QProcess(self)
        self.proc.readyReadStandardOutput.connect(self.events)
        self.proc.readyReadStandardError.connect(
            lambda: self.log.appendPlainText(bytes(self.proc.readAllStandardError()).decode(errors="replace")
                                             .replace("\r", "\n").rstrip("\n")))
        self.proc.finished.connect(self.ended)
        self.proc.errorOccurred.connect(self.process_error)
        self.show()

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.result = {"message": self.proc.errorString()}
            self.ended(1, None)

    def events(self):
        self.buf += bytes(self.proc.readAllStandardOutput())
        *lines, self.buf = self.buf.split(b"\n")
        for line in lines:
            try:
                self.handle(json.loads(line))
            except ValueError:
                continue

    def handle(self, e):
        kind = e.get("event")
        if kind == "phase":
            self.set_step(e.get("message", "Updating Strata…"))
            self.bar.setRange(0, 0)
            self.detail.clear()
        elif kind is None and "ok" in e:
            self.result = None
            if not e["ok"]:
                error = e.get("error") or next((r["error"] for r in e.get("results", []) if r.get("error")), None)
                message = (error.get("message") if isinstance(error, dict) else error) or "Strata could not finish the update."
                self.result = {"message": message}
                self.log.appendPlainText(message)
        elif kind == "step":
            self.set_step(f"Step {e.get('n')}: {e.get('title', '')}")
            self.bar.setRange(0, 0)
        elif kind == "progress" and (total := e.get("total_bytes") or e.get("total")):
            done = min(e.get("done_bytes", e.get("done", 0)), total)
            now = time.time()
            if not self.last or self.last[0] != e.get("label"):
                self.last = (e.get("label"), now, done)
            label, t0, d0 = self.last
            speed = (done - d0) / max(now - t0, 1e-3)
            minutes = int((total - done) / speed // 60) if speed > 1e5 else 0
            eta = f", {minutes} min left" if minutes else ""
            scale, unit = (1e9, "GB") if total >= 1e9 else (1e6, "MB")
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * done / total))
            self.detail.setText(f"{label}: {done / scale:.1f} of {total / scale:.1f} {unit}"
                                + (f" · {speed / 1e6:.0f} MB/s{eta}" if speed > 1e5 else ""))
        elif kind in ("ok", "warning"):
            self.detail.setText(("Note: " if kind == "warning" else "") + e.get("message", ""))
        elif kind == "error":
            self.result = e
        elif kind == "done":
            self.config = e.get("run_config")

    def ended(self, code, _status):
        if self.proc:
            self.events()
        self.proc = None
        if self.strata_build and self.stopping:
            code = 1
        if self.strata_build and code == 0:
            try:
                self.config = strata.register(strata.installed_model(self.config), build=dict(self.strata_build, config=self.config))
            except Exception as exc:
                code = 1
                self.result = {"message": f"Couldn’t add the Strata model. {exc}"}
        self.bar.setRange(0, 1000)
        e = self.result or {}
        if code == 0:
            self.bar.setValue(1000)
            self.set_step("Done")
        elif e.get("kind") == "interrupted":
            self.set_step("Stopped. Start it again to continue where it left off.")
        else:
            self.set_step("Couldn’t finish")
            self.detail.setText(e.get("message", f"Exit code {code}. See Activity for details.")
                                + (f"\n{e['hint']}" if e.get("hint") else ""))
        self.stop_btn.setVisible(code != 0)
        self.finished.emit(code, self.config if code == 0 else None)


class Welcome(QDialog):
    """Prepare a separate checkout with its own Python environment and run configs."""
    def __init__(self, parent=None):
        super().__init__(parent, objectName="root")
        self.setWindowTitle("Install PolyStrata")
        self.resize(760, 540)
        self.proc, self.checks = None, []
        title = QLabel("Install PolyStrata", objectName="title")
        intro = QLabel("PolyStudio downloads PolyStrata from GitHub. Each installation has its own "
                       "engine, updates and settings. Model files can be shared across runtimes.", wordWrap=True)
        cards = graphics_cards()
        pc = QLabel(f"Graphics card: {', '.join(cards) or 'no NVIDIA or AMD card found'}<br>"
                    f"RAM: {ram_gb():.0f} GB", objectName="muted")
        self.problems = QLabel(wordWrap=True, objectName="problemtext")
        self.problems.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        base = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation))
        self.folder = QLineEdit(str(base / "polystudio" / "PolyStrata"), readOnly=True)
        self.folder.textChanged.connect(self.refresh)
        self.change = QPushButton("Change…")
        self.change.clicked.connect(self.choose)
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(self.change)
        self.space = QLabel(objectName="muted", wordWrap=True)
        self.go = QPushButton("Install PolyStrata", objectName="primary")
        self.go.clicked.connect(self.install)
        self.retry = QPushButton("Check again")
        self.retry.clicked.connect(self.refresh)
        self.have = QPushButton("Cancel" if parent else "Use an existing installation…", objectName="flat")
        self.have.clicked.connect(self.reject if parent else self.pick)
        buttons = QHBoxLayout()
        buttons.addWidget(self.go)
        buttons.addWidget(self.retry)
        buttons.addStretch()
        buttons.addWidget(self.have)
        self.state = QLabel(objectName="status", wordWrap=True)
        self.bar = QProgressBar(maximum=100, textVisible=False)
        self.bar.setFixedHeight(6)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setFont(QApplication.font("QPlainTextEdit"))
        for w in (self.state, self.bar, self.log):
            w.hide()
        box = QFrame(objectName="center")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(24, 24, 24, 24)
        lay.setSpacing(10)
        for w in (title, intro, pc, self.problems, QLabel("Install to", objectName="caption")):
            lay.addWidget(w)
        lay.addLayout(row)
        lay.addWidget(self.space)
        lay.addLayout(buttons)
        for w in (self.state, self.bar, self.log):
            lay.addWidget(w)
        lay.addStretch()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.addWidget(box)
        self.refresh()

    def refresh(self):
        problems = missing_tools()
        d = Path(self.folder.text()).expanduser()
        if d.exists() and (not d.is_dir() or any(d.iterdir())):
            problems.append((f"{d} already has files in it. Pick an empty or new folder.", None))
        self.problems.setText("<br>".join(f"<b>{p}</b>" + (f" Run this in a terminal, then press Check again:"
                                                            f"<br><code>{c}</code>" if c else "") for p, c in problems))
        self.problems.setVisible(bool(problems))
        self.data = data_dir(self.parent().root() if self.parent() else d)
        self.space.setText(f"{free_gb(d):.0f} GB free. PolyStrata needs about 2 GB before models.\n"
                           f"Shared model folder · {self.data}")
        self.go.setEnabled(not problems and self.proc is None)
        self.retry.setVisible(bool(problems))

    def choose(self):
        d = QFileDialog.getExistingDirectory(self, "Folder to install PolyStrata in", str(Path.home()))
        if d:
            self.folder.setText(str(Path(d) / "PolyStrata"))

    @staticmethod
    def existing(parent):
        d = QFileDialog.getExistingDirectory(parent, "PolyStrata folder (the one with setup.sh)", str(Path.home()))
        if d and (Path(d) / "terminal" / "serve" / "server.py").is_file():
            return Path(d).resolve()
        elif d:
            QMessageBox.warning(parent, "PolyStudio", f"{d} isn't a PolyStrata folder (it has no terminal/serve/server.py).")

    def pick(self):
        if d := self.existing(self):
            self.target = d
            self.accept()

    def reject(self):
        if not self.proc:
            super().reject()

    def install(self):
        self.target = Path(self.folder.text()).resolve()
        for w in (self.state, self.bar, self.log):
            w.show()
        self.state.setText("Downloading PolyStrata from GitHub…")
        self.run(["git", "clone", "--progress", REPO, str(self.target)], self.cloned)

    def run(self, cmd, then):
        """cmd: a command, or "setup" and setup's arguments."""
        for w in (self.go, self.have, self.change):
            w.setEnabled(False)
        self.log.appendPlainText("$ " + " ".join(cmd))
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.output)
        self.proc.finished.connect(lambda code, _s: then(code))
        self.proc.errorOccurred.connect(lambda error: self.failed(self.proc.errorString())
                                        if error == QProcess.ProcessError.FailedToStart else None)
        if cmd[0] == "setup":
            start_setup(self.proc, self.target, *cmd[1:], "--data-dir", str(self.data),
                        env={"STRATA_SETTINGS_FILE": str(MANAGED_SETTINGS)})
        else:
            self.proc.start(cmd[0], cmd[1:])
            self.proc.closeWriteChannel()

    def output(self):
        text = bytes(self.proc.readAllStandardOutput()).decode(errors="replace").replace("\r", "\n")
        for line in text.splitlines():
            if (m := re.search(r"Receiving objects:\s+(\d+)%", line)):
                self.bar.setValue(int(m.group(1)))
            elif line.startswith("{"):                   # setup's JSON lines
                try:
                    e = json.loads(line)
                except ValueError:
                    e = {}
                if e.get("event") in ("ok", "warning", "error"):
                    mark = {"ok": "✓", "warning": "!", "error": "✗"}[e["event"]]
                    self.checks.append(f"{mark} {e.get('message', '')}" + (f"\n   {e['hint']}" if e.get("hint") else ""))
                continue
            elif "objects:" in line:                     # git's other counters: one line each, not a hundred
                continue
            self.log.appendPlainText(line)

    def cloned(self, code):
        if code:
            return self.failed("Downloading PolyStrata failed. Check the internet connection and the output below.")
        self.state.setText("Checking this machine and preparing PolyStrata's Python environment…")
        self.bar.setRange(0, 0)
        self.checks = []
        self.run(["setup", "--check", "--output", "jsonl"], self.checked)

    def checked(self, code):
        self.proc = None
        self.bar.setRange(0, 100)
        self.log.appendPlainText("\n".join(self.checks))
        if code:
            return self.failed("PolyStrata's check found a problem:\n" + "\n".join(c for c in self.checks if c[0] != "✓"))
        self.bar.setValue(100)
        self.state.setText("PolyStrata is installed.")
        QSettings("polystrata", "manager").setValue("managedRoot", str(self.target))
        self.accept()

    def failed(self, why):
        self.proc = None
        self.state.setText(why)
        self.go.setText("Try again")
        self.go.clicked.disconnect()
        self.go.clicked.connect(self.again)
        self.go.setEnabled(True)
        self.have.setEnabled(True)
        self.change.setEnabled(True)

    def again(self):
        if Path(self.folder.text()).resolve() != self.target:
            return self.install()
        if self.target.exists() and (self.target / "setup.sh").exists():
            self.cloned(0)                               # the clone worked; only the check is repeated
        else:
            shutil.rmtree(self.target, ignore_errors=True) if self.target.exists() and not any(
                p.name != ".git" for p in self.target.iterdir()) else None
            self.install()


class SizeTable(QTreeWidget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def fit_height(self):
        h = self.header().sizeHint().height() + 2 * self.frameWidth()
        for i in range(self.topLevelItemCount()):
            h += max(self.sizeHintForRow(i), 24)
        self.setFixedHeight(h)

    def fit_columns(self):
        self.setColumnHidden(5, not any(self.topLevelItem(i).text(5) for i in range(self.topLevelItemCount())))
        self.spread_columns()
        self.fit_height()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.spread_columns()

    def spread_columns(self):
        cols = range(5 if self.isColumnHidden(5) else 6)
        widths = [max(self.header().sectionSizeHint(c), min(190, self.sizeHintForColumn(c))) for c in cols]
        spare = max(0, self.viewport().width() - sum(widths)) // len(cols)
        for c, width in enumerate(widths):
            self.setColumnWidth(c, width + spare)

class Discover(QWidget):
    """Download models: every family and size setup offers, what fits this machine, uncensored versions from Hugging Face,
    links to each one's pages, and the installs, side by side, each with its own progress and Stop."""
    added = pyqtSignal(object)                           # the run config setup wrote
    runs_changed = pyqtSignal()                          # a download started or ended

    def __init__(self, host):
        super().__init__()
        self.host, self.cat, self.community, self.target = host, None, None, None
        self.strata_cat, self.strata_count, self.strata_exe = {}, 0, ""
        self.strata_request = None
        self.ps_installed = is_install(host.root())
        self.reading = self.reread = False
        self.chosen_runtime = None
        self.runs = {}                                  # key -> SetupRun, shown in the downloads list
        self.background = Background()
        self.pc = QLabel(objectName="muted", wordWrap=True)
        own = QPushButton(icon("folder"), " Import model…", toolTip="Use a model file already on this machine")
        own.clicked.connect(host.add_model)
        self.reuse = QPushButton("Reuse in PolyStrata", toolTip="Use a GGUF from another PolyStrata installation without copying it")
        self.reuse.setMenu(QMenu(self.reuse))
        self.reuse.menu().setToolTipsVisible(True)
        self.reuse.hide()
        head = QHBoxLayout()
        head.addWidget(QLabel("Download models", objectName="title"))
        head.addSpacing(14)
        head.addWidget(self.pc, 1)
        self.image_models = QPushButton("Image models…", objectName="linkbtn")
        head.addWidget(self.image_models)
        head.addWidget(self.reuse)
        head.addWidget(own)

        self.rec_why = QLabel(wordWrap=True, objectName="whyText")
        self.rec_why.hide()
        self.why_btn = QPushButton("Why PolyStrata recommends this size", objectName="linkbtn", checkable=True)
        self.why_btn.toggled.connect(self.rec_why.setVisible)
        self.search = QLineEdit(placeholderText="Search models", clearButtonEnabled=True,
                                toolTip="Search all models by name or enter a Hugging Face repository")
        self.search.addAction(icon("search", GREY), QLineEdit.ActionPosition.LeadingPosition)
        self.search_timer = QTimer(self, singleShot=True, interval=400)
        self.search_timer.timeout.connect(self.search_hub)
        self.search.textChanged.connect(self.search_changed)
        self.families = QListWidget()
        self.families.setItemDelegate(ModelList(self.families))
        self.families.setMouseTracking(True)
        self.families.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.families.currentItemChanged.connect(self.entry_changed)
        self.title = QLabel(objectName="title", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.about = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText)
        self.stats = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText)
        self.links = QHBoxLayout()
        self.links.setSpacing(6)
        self.warning = QLabel(wordWrap=True, objectName="muted", textFormat=Qt.TextFormat.PlainText)
        self.readme = Readme()
        self.repo = None
        self.options_label = QLabel("Download options", objectName="caption")
        self.options_label.setContentsMargins(0, 6, 0, 0)
        self.readme_label = QLabel("README", objectName="caption")
        self.readme_label.setContentsMargins(0, 14, 0, 0)
        self.sizes = SizeTable(rootIsDecorated=False, uniformRowHeights=True)
        self.sizes.setHeaderLabels(["Size", "Download", "RAM", "Fit", "Source", "Status"])
        self.sizes.headerItem().setToolTip(2, "Estimated RAM needed")
        self.sizes.header().setMinimumSectionSize(55)
        self.sizes.currentItemChanged.connect(self.size_changed)
        self.size_about = QLabel(wordWrap=True)
        self.size_about.setContentsMargins(0, 4, 0, 0)
        self.size_about.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.selection = QLabel(objectName="status", textFormat=Qt.TextFormat.PlainText)
        self.selection.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.context = QComboBox()
        self.vision = QComboBox()
        self.vision.addItems(["Automatic", "Yes", "No"])
        self.runtime = QComboBox()
        self.runtime.currentIndexChanged.connect(self.runtime_changed)
        for c in (self.context, self.vision, self.runtime):
            c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.where = QLabel(objectName="muted", wordWrap=True)
        move = QPushButton("Change…", objectName="small")
        move.clicked.connect(self.choose_dir)
        self.check = QPushButton("Check with PolyStrata")
        self.check.setToolTip("Reads the files' headers from Hugging Face (a few MB) to see whether PolyStrata runs it")
        self.check.clicked.connect(self.check_variant)
        self.download = QPushButton("Download", objectName="primary")
        self.download.clicked.connect(self.install)
        self.opts = QWidget()
        opts = QHBoxLayout(self.opts)
        opts.setContentsMargins(0, 0, 0, 0)
        self.context_label = QLabel("Context", objectName="muted")
        self.vision_label = QLabel("Reads pictures", objectName="muted")
        self.runtime_label = QLabel("Runtime", objectName="muted")
        for label, w in ((self.context_label, self.context), (self.vision_label, self.vision),
                         (self.runtime_label, self.runtime)):
            opts.addWidget(label)
            opts.addWidget(w)
            opts.addSpacing(4)
        opts.addStretch()
        where = QHBoxLayout()
        where.addWidget(self.where, 1)
        where.addWidget(move)
        go = QHBoxLayout()
        go.addWidget(self.selection, 1)
        go.addWidget(self.check)
        go.addWidget(self.download)
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(14, 0, 0, 0)
        content = QWidget()
        r = QVBoxLayout(content)
        r.setContentsMargins(0, 2, 6, 0)
        r.setSpacing(8)
        for x in (self.title, self.about, self.stats, self.links, self.warning, self.options_label, self.sizes,
                  self.why_btn, self.rec_why, self.size_about, self.opts, where, go, self.readme_label, self.readme):
            (r.addLayout if isinstance(x, QHBoxLayout) else r.addWidget)(x)
        self.detail_scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        self.detail_scroll.setWidget(content)
        for w in (self.sizes, self.readme):
            w.viewport().installEventFilter(self)
        self.prompt = QLabel("Select a model to see available sizes.", objectName="muted",
                             alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        column.addWidget(self.prompt, 1)
        column.addWidget(self.detail_scroll, 1)
        split = QSplitter(childrenCollapsible=False)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 16, 0)
        lv.addWidget(self.search)
        lv.addWidget(self.families, 3)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([320, 700])
        self.error = QLabel(wordWrap=True, objectName="problemtext")
        self.error.hide()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        lay.addLayout(head)
        lay.addWidget(self.error)
        lay.addWidget(split, 1)
        self.downloads_label = QLabel(objectName="caption")
        self.downloads_scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        rows = QWidget()
        self.downloads_lay = QVBoxLayout(rows)
        self.downloads_lay.setContentsMargins(0, 0, 0, 0)
        self.downloads_lay.setSpacing(8)
        self.downloads_scroll.setWidget(rows)
        self.downloads_box = QWidget()
        dl = QVBoxLayout(self.downloads_box)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(6)
        dl.addWidget(QFrame(objectName="rule"))
        dl.addWidget(self.downloads_label)
        dl.addWidget(self.downloads_scroll)
        self.downloads_box.hide()
        lay.addWidget(self.downloads_box)
        self.fams = {}
        self.settings = QSettings("polystrata", "manager")
        self.collapsed = set(self.settings.value("collapsedDownloads", [], type=list))
        self.search_collapsed = set()
        self.header("FEATURED GGUF MODELS")
        for repo, title in FEATURED.items():
            self.entry(title, "ggml-org · Hugging Face", [], ("hub", {"id": repo, "featured": True}))
        self.search_status = QListWidgetItem()
        self.search_status.setFlags(Qt.ItemFlag.NoItemFlags)
        self.search_status.setData(ModelList.SUB, " ")
        self.families.addItem(self.search_status)
        self.hub_end = self.families.count()
        self.search_changed()
        self.entry_changed(None)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and obj in (self.sizes.viewport(), self.readme.viewport()):
            step = event.pixelDelta().y() or event.angleDelta().y() // 2
            if step:
                bar = self.detail_scroll.verticalScrollBar()
                bar.setValue(bar.value() - step)
                return True
        return super().eventFilter(obj, event)

    def running(self):
        return any(run.running() for run in self.runs.values())

    def installing_strata(self):
        return any(run.strata_build and run.running() for run in self.runs.values())

    def busy_with(self, key):
        run = self.runs.get(key)
        return bool(run and run.running())

    @staticmethod
    def key_of(s):
        """What a download row stands for: one size of a family, or one GGUF variant."""
        if not s:
            return None
        if "variant" in s:
            return "variant", s["repo"], s["variant"]
        return s.get("runtime", "setup"), s["family"], s["model"]

    def start_run(self, key, name, begin):
        """Adds a download row and lets begin(run) start it. Only one run per size or file."""
        if self.busy_with(key):
            return
        if old := self.runs.pop(key, None):
            self.discard(old)
        run = SetupRun(self.host.setup_log, name)
        run.finished.connect(lambda code, config, r=run: self.job_finished(r, code, config))
        self.runs[key] = run
        self.downloads_lay.addWidget(run)
        begin(run)
        self.fit_downloads()
        self.update_where()
        self.runs_changed.emit()

    def start_setup(self, key, name, args):
        self.start_run(key, name, lambda run: run.start(self.host.root(), args))

    def discard(self, run):
        self.downloads_lay.removeWidget(run)
        run.hide()
        run.deleteLater()

    def forget(self, run):
        for key, r in list(self.runs.items()):
            if r is run:
                del self.runs[key]
        self.discard(run)
        self.fit_downloads()
        self.update_where()
        self.runs_changed.emit()

    def job_finished(self, run, code, config):
        if code == 0 or run.stopping:
            self.forget(run)                            # a finished or stopped download leaves the list
        else:
            run.stop_btn.setText("Dismiss")             # a failed one stays until it is dismissed
            run.stop_btn.clicked.disconnect()
            run.stop_btn.clicked.connect(lambda: self.forget(run))
            self.update_where()
            self.runs_changed.emit()
        if code == 0:
            self.added.emit(config)

    def fit_downloads(self):
        """Shows the downloads list sized to its rows, two rows tall at most; more scroll."""
        runs = list(self.runs.values())
        self.downloads_box.setVisible(bool(runs))
        if not runs:
            return
        self.downloads_label.setText(f"Downloads ({len(runs)})")
        gap = self.downloads_lay.spacing()
        heights = [max(run.sizeHint().height(), 44) for run in runs]
        self.downloads_scroll.setFixedHeight(min(sum(heights) + gap * (len(heights) - 1),
                                                 sum(heights[:2]) + gap))

    def load(self, refresh=False):
        """Reads the catalog in the background (setup's tables and the machine check) and fills the page; the uncensored
        list comes from Hugging Face the same way."""
        exe = strata.executable()
        if exe != self.strata_exe or (exe and (refresh or not self.strata_cat and not self.strata_request)):
            self.strata_exe = exe
            self.strata_request = request = object()
            if exe:
                self.background.run(lambda: strata.catalog(exe), lambda r: self.strata_loaded(request, r))
            else:
                self.strata_loaded(request, {})
        menu = self.reuse.menu()
        menu.clear()
        for path in self.host.shared_models() if self.ps_installed else ():
            action = menu.addAction(path.name.replace("&", "&&"), lambda checked=False, p=path: self.host.reuse_model(p))
            action.setToolTip(str(path))
        self.reuse.setVisible(not menu.isEmpty())
        retry = not isinstance(self.community, dict) and self.community != "searching"
        first = self.cat is None
        if not first and not refresh and not retry and self.error.isHidden():
            return self.update_where()
        if self.reading:
            self.reread = self.reread or refresh
            return
        self.reading = True
        if first:
            self.pc.setText("Reading hardware information…")
        if not self.ps_installed:
            self.background.run(lambda: {"cards": graphics_cards()}, lambda r: self.loaded(r, retry))
            return
        root, files = self.host.root(), self.host.installed_files()
        self.background.run(lambda: catalog(root, files), lambda r: self.loaded(r, retry))

    def strata_loaded(self, request, result):
        if request is not self.strata_request:
            return
        self.strata_request = None
        previous = self.selected()
        if self.hub_end <= self.families.currentRow() < self.hub_end + self.strata_count:
            self.families.setCurrentRow(-1)
        for _ in range(self.strata_count):
            self.families.takeItem(self.hub_end)
        self.strata_cat = {} if isinstance(result, Exception) else result
        self.strata_count = 0
        if isinstance(result, Exception):
            item = QListWidgetItem("Strata catalog unavailable")
            item.setToolTip(str(result))
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.add_entry(item, "strata")
        elif self.strata_cat.get("families"):
            self.fill_catalog(self.strata_cat, "strata")
        self.filter_list()
        if previous and previous.get("runtime") == "strata" and "family" in previous:
            self.show_family(previous["family"], previous["model"], "strata")

    def loaded(self, result, retry):
        previous = self.selected()
        self.reading = False
        if self.reread:
            self.reread = False
            return self.load(refresh=True)
        failed = isinstance(result, Exception)
        if failed:
            self.error.setText("PolyStrata catalog unavailable. You can still search Hugging Face and import GGUF files.")
            self.error.setToolTip(str(result))
        self.error.setVisible(failed)
        self.cat = {} if failed else result
        pc = self.cat.get("this_pc") or {}
        cards = self.cat.get("cards") or [f"{g['name']} {g['vram_gb']:.0f} GB" for g in pc.get("gpus", [])]
        self.pc.setText(" · ".join([*cards, f"{ram_gb():.0f} GB RAM"]))
        self.fams = {f["family"]: f for f in self.cat.get("families", [])}
        context = self.context.currentData()
        self.context.clear()
        self.context.addItem("Automatic", None)
        for n in self.cat.get("contexts", []):
            self.context.addItem(f"{n // 1024}K tokens", n)
        self.context.setCurrentIndex(max(0, self.context.findData(context)))
        if retry:
            if self.fams:
                self.community = "searching"
                self.background.run(lambda: community_models(self.fams.values()), self.found)
            else:
                self.community = {}
        self.fill_list()
        if self.families.currentItem():
            if self.selected():
                self.check_files(self.sizes.currentItem())
            self.update_where()
        elif previous and "family" in previous:
            self.show_family(previous["family"], previous["model"])

    def fill_list(self):
        # Refresh only PolyStrata and its community uploads.
        start = self.hub_end + self.strata_count
        if self.families.currentRow() >= start:
            self.families.setCurrentRow(-1)
        while self.families.count() > start:
            self.families.takeItem(self.families.count() - 1)
        if self.fams:
            self.fill_catalog(self.cat, "family")
            self.header("UNCENSORED · COMMUNITY UPLOADS")
            self.fill_community()
        self.filter_list()

    def fill_catalog(self, cat, kind):
        rec = cat.get("recommendation") or {}
        self.header("STRATA CATALOG" if kind == "strata" else "POLYSTRATA CATALOG", kind)
        rank = lambda f: (f["family"] != rec.get("family"), f["experimental"], not any(s["on_this_pc"] == "fits" for s in f["sizes"]))
        for f in sorted(cat["families"], key=rank):
            chips = [(t, c) for t, c, on in (("Recommended", ACCENT, f["family"] == rec.get("family")),
                                             ("Installed", GREEN, any(s["installed"] for s in f["sizes"])),
                                             ("Experimental", AMBER, f["experimental"])) if on]
            n = len(f["sizes"])
            sub = " · ".join(x for x in ((f.get("repo") or "").split("/")[0], f"{n} size{'s' * (n != 1)}",
                                         "reads pictures" if f.get("images") else "") if x)
            self.entry(f["title"], sub, chips, (kind, f))

    def fill_community(self):
        if isinstance(self.community, dict) and self.community:
            for fam in self.fams:
                for m in self.community.get(fam, []):
                    owner, name = m["id"].split("/")
                    self.entry(repo_title(name), f"{owner} · {self.fams[fam]['title']} · {count(m['downloads'])} downloads",
                               [], ("community", m))
        else:
            item = QListWidgetItem("Searching Hugging Face…" if self.community == "searching" else
                                   "No community variants found." if isinstance(self.community, dict) else
                                   f"Couldn't reach Hugging Face: {self.community}")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            item.setData(ModelList.SUB, " ")
            self.families.addItem(item)
            self.community_note = item

    def search_changed(self):
        if not self.families.count():
            return
        self.search_timer.stop()
        self.search_collapsed.clear()
        self.search_id = object()
        query = self.search.text().strip()
        boundary = self.families.row(self.search_status)
        if boundary < self.families.currentRow() < self.hub_end:
            self.families.setCurrentRow(-1)
        while self.hub_end > boundary + 1:
            self.hub_end -= 1
            self.families.takeItem(self.hub_end)
        self.search_status.setHidden(not query)
        self.search_status.setText("Searching Hugging Face…")
        if query:
            self.search_timer.start()
        self.filter_list()

    def search_hub(self):
        query, request = self.search.text().strip(), self.search_id

        def done(result):
            if request is not self.search_id:
                return
            if isinstance(result, Exception):
                self.search_status.setText(f"Couldn’t search Hugging Face. {result}")
                return
            self.header("HUGGING FACE RESULTS", "hub")
            known = (self.cat or {}).get("architectures")
            for m in result:
                owner, name = m["id"].split("/")
                arch = (m.get("gguf") or {}).get("architecture")
                unsupported = bool(arch and known and arch not in known)
                self.entry(repo_title(name), f"{owner} · {count(m.get('downloads') or 0)} downloads", [],
                           ("hub", {"id": m["id"], "unsupported": unsupported, "arch": arch}))
            self.filter_list()

        self.background.run(lambda: search_models(query), done)

    def filter_list(self):
        """Filter the catalog locally. Keep Hugging Face's own matches, skipping repositories already visible."""
        words = self.search.text().lower().split()
        header, matched, seen = None, False, set()
        collapsed = self.search_collapsed if words else self.collapsed
        folded = False
        for i in range(self.families.count()):
            item = self.families.item(i)
            if item is self.search_status:
                continue
            if item.data(ModelList.SECTION):
                header = item
                folded = item.text() in collapsed
                button = self.families.itemWidget(item)
                button.setChecked(not folded)
                button.setIcon(icon("right" if folded else "down"))
                item.setHidden(bool(words))
                continue
            d = item.data(Qt.ItemDataRole.UserRole)
            if not d:
                item.setHidden(folded or bool(words))
                continue
            kind, model = d
            if kind == "hub" and not model.get("featured"):
                hide = model["id"] in seen
            else:
                text = " ".join([item.text(), item.data(ModelList.SUB) or "", model.get("about") or "",
                                 *(s["model"] for s in model.get("sizes", [])),
                                 model.get("by") or "", model.get("repo") or model.get("id") or ""]).lower()
                hide = not all(w in text for w in words) or (kind == "hub" and model["id"] in seen)
            item.setHidden(hide or folded)
            if not hide:
                matched = True
                if kind in ("community", "hub"):
                    seen.add(model["id"])
                if header:
                    header.setHidden(False)
        if self.families.row(self.search_status) + 1 < self.hub_end:
            self.search_status.setText(f'No models match "{self.search.text().strip()}".')
            self.search_status.setHidden(matched)
        current = self.families.currentItem()
        if current and current.isHidden():
            self.families.setCurrentRow(-1)
        if not llamacpp.executable() and not self.ps_installed and not self.host.strata_available(None):
            self.prompt.setText("Choose a runtime under Runtimes.\n"
                                "You can browse models before choosing a runtime.")
        elif not words:
            self.prompt.setText("Search Hugging Face or select a model to compare sizes and runtimes.\n"
                                "Already have a model file? Choose Import model.")
        else:
            self.prompt.setText("Select a model to see sizes and runtimes." if matched else
                                "Search for GGUF models on Hugging Face.")

    def header(self, text, kind=None):
        item = QListWidgetItem(text)
        item.setData(ModelList.SECTION, True)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        self.add_entry(item, kind)
        button = QPushButton(text, objectName="family", checkable=True, focusPolicy=Qt.FocusPolicy.TabFocus,
                             cursor=Qt.CursorShape.PointingHandCursor)
        self.families.setItemWidget(item, button)

        def toggle(opened):
            collapsed = self.search_collapsed if self.search.text().strip() else self.collapsed
            if opened:
                collapsed.discard(text)
            else:
                collapsed.add(text)
            if collapsed is self.collapsed:
                self.settings.setValue("collapsedDownloads", sorted(collapsed))
            self.filter_list()

        button.clicked.connect(toggle)

    def add_entry(self, item, kind):
        if kind == "hub":
            self.families.insertItem(self.hub_end, item)
            self.hub_end += 1
        elif kind == "strata":
            self.families.insertItem(self.hub_end + self.strata_count, item)
            self.strata_count += 1
        else:
            self.families.addItem(item)

    def entry(self, title, sub, chips, data):
        item = QListWidgetItem(title)
        item.setData(ModelList.SUB, sub)
        item.setData(ModelList.CHIPS, chips)
        item.setData(Qt.ItemDataRole.UserRole, data)
        self.add_entry(item, None if data[1].get("featured") else data[0])

    def found(self, result):
        self.community = result if isinstance(result, dict) else str(result)
        # Append results without rebuilding the active family or resetting its size.
        if not self.fams:
            return
        self.families.takeItem(self.families.row(self.community_note))
        self.fill_community()
        self.filter_list()

    def show_family(self, family, model=None, kind="family"):
        for i in range(self.families.count()):
            item = self.families.item(i)
            d = item.data(Qt.ItemDataRole.UserRole)
            if item.isHidden() or not d or d[0] != kind or d[1]["family"] != family:
                continue
            if any(s["model"] == model for s in d[1]["sizes"]):
                self.families.setCurrentItem(item)
                for j in range(self.sizes.topLevelItemCount()):
                    row = self.sizes.topLevelItem(j)
                    option = row.data(0, Qt.ItemDataRole.UserRole)
                    if option.get("family") == family and option["model"] == model:
                        self.sizes.setCurrentItem(row)
                        break
            return

    def set_links(self, links):
        while self.links.count():
            w = self.links.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        for text, url in links:
            if url:
                b = QPushButton(text + "  ↗", objectName="linkbtn", toolTip=url, cursor=Qt.CursorShape.PointingHandCursor)
                b.clicked.connect(lambda _, u=url: QDesktopServices.openUrl(QUrl(u)))
                self.links.addWidget(b)
        self.links.addStretch()

    def entry_changed(self, item, _prev=None):
        d = item and item.data(Qt.ItemDataRole.UserRole)
        self.detail_scroll.setVisible(bool(d))
        self.prompt.setVisible(not d)
        self.detail_scroll.verticalScrollBar().setValue(0)
        self.info = {}
        self.repo = None
        self.sizes.blockSignals(True)
        self.sizes.clear()
        self.sizes.blockSignals(False)
        self.why_btn.setChecked(False)
        self.why_btn.hide()
        self.selection.clear()
        self.size_about.clear()
        self.check.hide()
        if not d:
            self.title.clear()
            self.about.clear()
            self.set_links([])
            self.download.setEnabled(False)
            return
        kind, entry = d
        self.upload = kind in ("hub", "community")
        self.family = f = self.fams.get(entry.get("family"), {"sizes": []}) if self.upload else entry
        self.readme.setVisible(kind != "strata")
        self.readme_label.setVisible(kind != "strata")
        self.hub = kind == "hub"
        self.upload_arch = entry.get("arch")
        self.unsupported = entry.get("unsupported", False) or entry.get("featured", False)
        self.readme.clear()
        if self.upload:
            owner, name = entry["id"].split("/")
            self.title.setText(FEATURED.get(entry["id"], repo_title(name)))
            if self.hub:
                self.about.setText(f"GGUF files from {owner} on Hugging Face")
            else:
                self.about.setText(f"Uploaded by {owner} · Uncensored version of {f['title']}")
            repos = [entry["id"]]
        else:
            self.title.setText(f["title"])
            self.about.setText(" · ".join(x for x in (f.get("by"), f.get("about"),
                                                       "experimental" if f["experimental"] else "") if x))
            repos = [] if kind == "strata" else list(dict.fromkeys(s["repo"] for s in f["sizes"] if s.get("repo")))
        self.info = dict.fromkeys(repos)
        rec = (self.strata_cat if kind == "strata" else self.cat or {}).get("recommendation") or {}
        best = None
        if not self.upload:
            preferred = next((s for s in f["sizes"] if s.get("on_this_pc") == "fits"), None)
            for s in sorted(f["sizes"], key=lambda s: s["download_gb"]):
                recommended = (f["family"], s["model"]) == (rec.get("family"), rec.get("model"))
                option = {"family": f["family"], **s}
                if kind == "strata":
                    option["runtime"] = "strata"
                row = self.add_option(option, "Installed" if s["installed"] else
                                      "Recommended" if recommended else "")
                if recommended or (best is None and s is preferred):
                    best = row
        if self.sizes.topLevelItemCount():
            self.sizes.setCurrentItem(best or self.sizes.topLevelItem(0))
        else:
            self.size_changed(None)
        self.update_options()
        for repo in repos:
            self.background.run(lambda r=repo: repo_info(r),
                                lambda result, r=repo, info=self.info: self.show_variants(r, info, result))

    def add_option(self, s, status):
        fit, ram = s.get("on_this_pc") or "?", s.get("ram_needed_gb")
        custom = "variant" in s
        source = s["repo"].split("/")[0] if custom else "Strata" if s.get("runtime") == "strata" else "PolyStrata"
        row = QTreeWidgetItem([s["model"], f"{s['download_gb']:.1f} GB", ("~" if custom else "") + f"{ram} GB" if ram else "",
                               fit, source, status])
        row.setForeground(3, QBrush(QColor(FIT_COLOUR.get(fit, AMBER))))
        row.setToolTip(0, s.get("variant") or s.get("filename") or s["model"])
        row.setToolTip(4, s.get("repo") or f"{source} setup")
        row.setData(0, Qt.ItemDataRole.UserRole, s)
        self.sizes.addTopLevelItem(row)
        return row

    def update_options(self):
        n = self.sizes.topLevelItemCount()
        self.options_label.setText(f"Download options ({n})")
        self.sizes.fit_columns()
        errors = [f"{repo} · {result}" for repo, result in self.info.items() if isinstance(result, Exception)]
        message = "Reading files from Hugging Face…" if None in self.info.values() else (
            "Couldn't load files from " + ", ".join(errors) if errors else
            "No complete GGUF models found in this repository." if not n else "")
        self.warning.setText(message)
        self.warning.setVisible(bool(message))

    def default_runtime(self, unsupported=False, arch=None):
        poly = self.ps_installed and not unsupported
        base = self.host.strata_available(arch)
        if self.chosen_runtime and (self.chosen_runtime != "polystrata" or poly) and (self.chosen_runtime != "strata" or base):
            return self.chosen_runtime
        if llamacpp.executable():
            return "llama.cpp"
        return "polystrata" if poly else "strata" if base else "llama.cpp"

    def variant_memory(self, gb, official):
        """Estimate RAM from the download size, using the closest catalog size when there is one."""
        near = min(official, key=lambda s: abs(s["download_gb"] - gb), default=None)
        if near and near.get("ram_needed_gb"):
            ram = round(gb + near["ram_needed_gb"] - near["download_gb"])
        else:
            ram = round(gb / 1.073741824 + 2) if gb else None
        fits = max((s["ram_needed_gb"] or 0 for s in official if s.get("on_this_pc") == "fits"), default=0)
        if not ram:
            fit = "Unknown"
        elif fits:
            fit = "fits" if ram <= fits else "may run slower"
        elif official:
            fit = "may run slower"
        else:
            fit = "fits" if ram <= ram_gb() else "Exceeds RAM"
        return ram, fit

    def apply_runtime(self, item, s):
        runtime = s.get("runtime") or self.default_runtime(self.unsupported)
        s["runtime"] = runtime
        files = (s.get("main_files") if runtime != "polystrata" else s.get("poly_files")) or s.get("files") or []
        if files:
            s["files"] = files
        gb = sum(f[1] for f in files) / 1e9
        ram, fit = self.variant_memory(gb, [] if runtime != "polystrata" else self.family.get("sizes", []))
        s.update(download_gb=gb, ram_needed_gb=ram, on_this_pc=fit,
                 about=", ".join(Path(p).name for p, _, _ in files))
        item.setText(1, f"{gb:.1f} GB")
        item.setText(2, ("~" if "variant" in s else "") + f"{ram} GB" if ram else "")
        item.setText(3, fit)
        item.setForeground(3, QBrush(QColor(FIT_COLOUR.get(fit, AMBER))))
        item.setData(0, Qt.ItemDataRole.UserRole, s)
        self.check_files(item)

    def runtime_changed(self, _index=None):
        item = self.sizes.currentItem()
        if not item:
            return
        s = item.data(0, Qt.ItemDataRole.UserRole)
        runtime = self.runtime.currentData()
        if "variant" not in s or not runtime or s.get("runtime") == runtime:
            return
        self.chosen_runtime = runtime
        for i in range(self.sizes.topLevelItemCount()):
            row = self.sizes.topLevelItem(i)
            option = row.data(0, Qt.ItemDataRole.UserRole)
            if "variant" in option:
                option["runtime"] = self.default_runtime(self.unsupported, option.get("arch"))
                self.apply_runtime(row, option)
        self.size_changed(item)

    def show_variants(self, repo, info, result):
        if info is not self.info:
            return
        info[repo] = result
        if isinstance(result, Exception):
            self.update_options()
            return
        if self.repo == repo:
            self.stats.setText(repo_stats(result))
            self.stats.show()
        arch = (result.get("gguf") or {}).get("architecture") or self.upload_arch
        known_arch = (self.cat or {}).get("architectures")
        if self.upload and arch and known_arch:
            self.unsupported = arch not in known_arch
        official = self.family["sizes"]
        known = {s.get("filename") for s in official if s.get("repo") == repo} if not self.upload else set()
        best = None
        variants = repo_variants(result, self.family.get("shard2")) if self.upload or any(known) else ()
        variants = sorted(variants, key=lambda kv: sum(f[1] for f in kv[1]))
        names = [Path(v).name for v, _ in variants]
        runtime = self.default_runtime(self.unsupported, arch)
        for v, files in variants:
            if Path(files[0][0]).name in known:
                continue
            main_files = [f for f in files if not optional_gguf(f[0])]
            if not main_files:
                continue
            chosen = main_files if runtime != "polystrata" else files
            gb = sum(f[1] for f in chosen) / 1e9
            ram, fit = self.variant_memory(gb, [] if runtime != "polystrata" else official)
            name = Path(v).name
            subfolder = name if names.count(name) == 1 else v.replace("/", "--")
            row = self.add_option({
                "repo": repo, "revision": result.get("sha", "main"), "model": quant_name(v), "variant": v,
                "check_required": self.hub, "runtime": runtime, "arch": arch,
                "files": chosen, "poly_files": files, "main_files": main_files,
                "download_gb": gb, "ram_needed_gb": ram, "on_this_pc": fit, "folder": subfolder,
                "about": ", ".join(Path(p).name for p, _, _ in chosen)}, "Custom")
            self.check_files(row)
            if fit == "fits" and best is None:
                best = row
        self.update_options()
        if not self.selected() and self.sizes.topLevelItemCount():
            self.sizes.setCurrentItem(best or self.sizes.topLevelItem(0))

    def size_changed(self, item, _prev=None):
        s = item.data(0, Qt.ItemDataRole.UserRole) if item else {}
        custom = "variant" in s
        base = not custom and s.get("runtime") == "strata"
        self.opts.setVisible(bool(s) and not base)
        for w in (self.context_label, self.context, self.vision_label, self.vision):
            w.setVisible(bool(s) and not custom)
        for w in (self.runtime_label, self.runtime):
            w.setVisible(bool(s) and custom)
        if custom:
            self.runtime.blockSignals(True)
            self.runtime.clear()
            self.runtime.addItem("llama.cpp", "llama.cpp")
            if self.host.strata_available(s.get("arch")):
                self.runtime.addItem("Strata", "strata")
            if self.ps_installed and not self.unsupported:
                self.runtime.addItem("PolyStrata", "polystrata")
            runtime = s.get("runtime") or self.default_runtime(self.unsupported, s.get("arch"))
            if self.runtime.findData(runtime) < 0:
                runtime = "llama.cpp"
            if s.get("runtime") != runtime:
                s["runtime"] = runtime
                if item:
                    item.setData(0, Qt.ItemDataRole.UserRole, s)
            self.runtime.setCurrentIndex(self.runtime.findData(runtime))
            self.runtime.blockSignals(False)
        else:
            runtime = "strata" if base else "polystrata"
        standalone = runtime != "polystrata"
        rec = (self.strata_cat if base else self.cat or {}).get("recommendation") or {}
        show_why = (not custom and s and s.get("family") == rec.get("family") and s["model"] == rec.get("model"))
        why = " ".join(t.strip().rstrip(".") + "." for t in [rec.get("why", ""), *rec.get("notes", [])] if t.strip())
        self.rec_why.setText(why)
        self.why_btn.setText("Why Strata recommends this size" if base else "Why PolyStrata recommends this size")
        self.why_btn.setVisible(bool(show_why and why))
        if not show_why or not why:
            self.why_btn.setChecked(False)
        self.vision.setEnabled(bool(s.get("images", self.family.get("images"))))
        can_check = custom and self.ps_installed and not self.unsupported and not standalone
        self.check.setVisible(can_check)
        self.check.setEnabled(can_check)
        label = STANDALONE[runtime].NAME if standalone else "PolyStrata"
        self.selection.setText(f"{s['model']}  ·  {s['download_gb']:.1f} GB  ·  {label}" if s else "")
        prefix = "Custom GGUF · Compatibility unverified · " if custom and not self.hub else ""
        if base:
            self.size_about.setText(html.escape(s.get("about") or ""))
        elif standalone:
            ram = s.get("ram_needed_gb")
            note = html.escape(s.get("about") or "")
            if ram:
                note += "<br>Memory is an estimate. Context and GPU offload affect actual usage."
            if runtime == "strata":
                note += "<br>Strata compatibility is unverified. Studio will check the files after download."
            elif s.get("arch") and s["arch"] not in strata.GGUF_ARCHS and strata.executable():
                note += "<br>Strata does not support this model type."
            else:
                note += " New architectures may need a newer llama-server."
            self.size_about.setText(note)
        else:
            self.size_about.setText(s.get("verdict") or prefix + html.escape(s.get("about") or ""))
        self.size_about.setVisible(bool(s))
        self.size_about.setToolTip(s.get("about") or "")
        repo = s.get("repo") if s else next(iter(self.info), None)
        self.set_links([(repo, f"{HF}/{repo}" if repo else None),
                        ("PolyStrata guide", self.family.get("guide") if not standalone else None), ("Licence", s.get("license"))])
        if repo != self.repo or not repo:
            self.repo = repo
            info = self.info.get(repo)
            self.stats.setVisible(isinstance(info, dict))
            self.stats.setText(repo_stats(info) if isinstance(info, dict) else "")
            self.readme.clear()
            self.load_readme()
        self.update_where()

    def load_readme(self):
        if self.readme.toPlainText():
            return
        repo = self.repo
        if not repo:
            return self.readme.note("No Hugging Face repository is listed for this model.")
        self.readme.note("Loading README…")

        def done(md):
            if self.repo != repo:
                return
            if isinstance(md, Exception) or not md:
                self.readme.note(f"README unavailable for {repo}. {md}")
                return
            self.readme.show_markdown(md, f"{HF}/{repo}/blob/main/")
        self.background.run(lambda: repo_readme(repo), done)

    def selected(self):
        family = self.families.currentItem()
        if not family or family.isHidden():
            return None
        item = self.sizes.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def check_variant(self):
        s = self.selected()
        if not s or not s.get("variant") or self.unsupported:
            return
        root = Path(self.host.root())
        py = venv_python(root)
        cmd = [str(py if py.exists() else sys.executable), str(root / "terminal" / "tools" / "strata_inspect.py"),
               f"hf:{s['repo']}", f"[{s['variant'][0]}]{s['variant'][1:]}"]   # a glob: only this variant, not its mtp- file
        self.check.setEnabled(False)
        self.size_about.setText("Reading the files' headers…")

        def done(r):
            if self.selected() != s:
                return
            self.check.setEnabled(True)
            if isinstance(r, Exception):
                return self.size_about.setText(f"The check didn't run: {r}")
            out = r.stdout.strip().splitlines()
            verdict = next((l.split(":", 1)[1].strip() for l in reversed(out) if l.startswith("Strata:")), "")
            passed = r.returncode == 0 and bool(verdict)
            if not verdict:
                verdict = (r.stderr.strip().splitlines() or ["Couldn’t verify this file."])[-1]
            verdict = re.sub(r";\s*install it with.*$", "", verdict)    # setup's command line; the button below does it
            colour = GREEN if passed else RED
            s["verdict"] = f"<span style='color:{colour}'>PolyStrata: {html.escape(verdict)}</span>"
            s["check_required"] = not passed
            self.sizes.currentItem().setData(0, Qt.ItemDataRole.UserRole, s)
            self.size_about.setText(s["verdict"])
            self.update_where()
            self.host.setup_log.appendPlainText(f"$ {' '.join(cmd)}\n{r.stdout}{r.stderr}")
        self.background.run(lambda: subprocess.run(cmd, capture_output=True, text=True, timeout=180, **NO_WINDOW),
                            done)

    def destination(self, s):
        if s and "family" in s and s.get("runtime") == "strata":
            return self.target or Path(self.strata_cat["data_dir"])
        return self.target or data_dir(self.host.root())

    def update_where(self):
        s = self.selected()
        d = self.destination(s)
        base = bool(s) and "family" in s and s.get("runtime") == "strata"
        need = (s.get("remaining_gb", s["download_gb"]) + 8) if s and not (base and s["installed"]) else 0
        free = free_gb(d)
        short = s and free < need
        shown = str(d).replace(str(Path.home()), "~", 1)
        self.where.setText(f"Model files go to {shown} · {free:.0f} GB free"
                           + (f" · <span style='color:{RED}'>about {need:.0f} GB needed</span>" if short else ""))
        downloading = bool(s) and self.busy_with(self.key_of(s))
        custom = bool(s) and "variant" in s
        standalone = custom and s.get("runtime") in STANDALONE
        allowed = not custom or standalone or (self.ps_installed and not self.unsupported and not s.get("check_required"))
        if base:
            allowed = self.host.strata_available(None) and self.strata_exe == strata.executable()
        self.download.setEnabled(bool(s) and allowed and not short and not downloading)
        if not s:
            self.download.setText("Download")
        elif base and not allowed:
            self.download.setText("Strata unavailable")
        elif self.unsupported and not standalone:
            self.download.setText("Unsupported by PolyStrata")
        elif downloading:
            self.download.setText("Downloading…")
        elif s.get("runtime") == "llama.cpp" and not llamacpp.executable():
            self.download.setText("Set up llama.cpp")
        else:
            name = self.runtime.currentText() if custom else "Strata" if base else "PolyStrata"
            self.download.setText(("Add with " if s.get("installed") else "Download with ") + name)

    def variant_folder(self, s):
        base = self.target or data_dir(self.host.root())
        return base / "community" / s["repo"].replace("/", "--") / s["folder"]

    def check_files(self, row):
        s = row.data(0, Qt.ItemDataRole.UserRole)
        if "variant" in s:
            folder = self.variant_folder(s)
            remaining = 0
            for path, size, _ in s["files"]:
                dest = folder / local_name(path, s["files"])
                if not dest.is_file() or dest.stat().st_size != size:
                    remaining += size
            s["remaining_gb"] = remaining / 1e9
            s["installed"] = not remaining
            row.setData(0, Qt.ItemDataRole.UserRole, s)
            row.setText(5, "Downloaded" if s["installed"] else "Custom")

    def choose_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Folder for model files", str(Path.home()))
        if d:
            self.target = Path(d)
            for i in range(self.sizes.topLevelItemCount()):
                self.check_files(self.sizes.topLevelItem(i))
            self.update_where()

    def install(self):
        s = self.selected()
        standalone = bool(s) and "variant" in s and s.get("runtime") in STANDALONE
        if (not s or (not standalone and (s.get("check_required") or self.unsupported))
                or self.busy_with(self.key_of(s))):
            return
        if s.get("variant"):
            return self.install_community(s)
        if s.get("runtime") == "strata":
            exe = strata.executable()
            if not self.host.strata_available(None) or exe != self.strata_exe:
                return
            if self.host.busy() or self.installing_strata():
                return QMessageBox.information(self, "Strata", "Wait for the current task to finish before starting Strata setup.")
            if self.host.srv.get("source") and self.host.srv.get("runtime") == strata.NAME:
                return QMessageBox.information(self, "Strata", "Stop the Strata server before installing another build.")
            name = f"{self.family['title']} · {s['model']}"
            folder = self.destination(s)
            if QMessageBox.question(self, "PolyStudio", f"Set up {name} with Strata in {folder}?\n"
                                    f"Model size: {s['download_gb']:.1f} GB. Strata may also download an engine and companion files."
                                    ) == QMessageBox.StandardButton.Yes:
                self.start_run(self.key_of(s), f"{name} · Strata",
                               lambda run: run.install_strata(exe, s["family"], s["model"], folder))
            return
        if not self.host.before_setup(f"Download {s['family']} {s['model']} for PolyStrata "
                                      f"({s['download_gb']:.0f} GB)?"):
            return
        args = ["--yes", "--no-start", "--family", s["family"], "--model", s["model"]]
        if self.context.currentData():
            args += ["--context", str(self.context.currentData())]
        if self.vision.isEnabled() and self.vision.currentIndex():
            args += ["--vision", "yes" if self.vision.currentIndex() == 1 else "no"]
        if s["family"] in ("qwen", "coder"):                 # as PolyStrata's own MCP installer does
            args += ["--experimental-speed-projection", "off"]
        args += ["--data-dir", str(self.target or data_dir(self.host.root()))]
        name = f"{self.family.get('title', s['family'])} · {s['model']}"
        self.start_setup(self.key_of(s), f"{name} · PolyStrata", args)

    def install_community(self, s):
        """Downloads the variant into <model folder>/community/<owner>--<repo>/<variant>, then hands the folder to
        setup (--custom-gguf), which matches it to a PolyStrata model by its header, or registers a standalone profile."""
        repo = s["repo"]
        if self.busy_with(self.key_of(s)):
            return
        name = f"{repo_title(repo.split('/')[-1])} · {s['model']}"
        if backend := STANDALONE.get(s.get("runtime")):
            if backend is llamacpp and not llamacpp.executable():
                self.host.pages.setCurrentIndex(3)
                return
            if not self.host.ensure_executable(backend):
                return
            folder = self.variant_folder(s)
            warning = "\n\nStrata may reject this variant. The files will stay on disk." if backend is strata else ""
            if not s.get("installed") and QMessageBox.question(
                    self, "PolyStudio", f"Download {repo} {s['model']} ({s['download_gb']:.1f} GB) for {backend.NAME}?{warning}"
                    ) != QMessageBox.StandardButton.Yes:
                return
            first_file = folder / local_name(s["files"][0][0], s["files"])

            def complete():
                return backend.register(first_file)
            self.start_run(self.key_of(s), f"{name} · {backend.NAME}",
                           lambda run: run.fetch(repo, s["files"], folder, self.host.root(), None, rev=s["revision"],
                                                 complete=complete))
            return
        if not self.host.before_setup(f"Download {repo} {s['model']} ({s['download_gb']:.0f} GB) from Hugging Face "
                                      f"and install it? This GGUF is outside PolyStrata’s setup list and may not run.", after_download=True):
            return
        folder = self.variant_folder(s)
        args = ["--yes", "--no-start", "--custom-gguf", str(folder)] + (["--data-dir", str(self.target)] if self.target else [])
        self.start_run(self.key_of(s), f"{name} · PolyStrata",
                       lambda run: run.fetch(repo, s["files"], folder, self.host.root(), args, rev=s["revision"],
                                             before=self.host.stop_polystrata))
