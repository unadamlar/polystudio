#!/usr/bin/env python3
"""PolyStudio desktop model manager."""
import atexit
import functools
import html
import json
import mmap
import os
import re
import shlex
import shutil
import socket
import subprocess
import struct
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path

import psutil
from PyQt6.QtCore import QEvent, QProcess, QRegularExpression, QSettings, QSize, QStandardPaths, Qt, QTimer, QUrl
from PyQt6.QtGui import (QDesktopServices, QDoubleValidator, QFontDatabase, QIcon, QIntValidator, QKeySequence,
                         QRegularExpressionValidator, QShortcut, QTextCursor)
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel,
                             QLayout, QLineEdit, QListWidgetItem, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QProgressDialog, QPushButton,
                             QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout,
                             QWidget, QWIDGETSIZE_MAX)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llamacpp  # noqa: E402
import polystrata  # noqa: E402
import strata  # noqa: E402
from polystrata import effective_args, parse_args, poly  # noqa: E402
import tuning  # noqa: E402
import updates  # noqa: E402
import usage  # noqa: E402
from model_files import QUANT_IN_NAME, SHARD, by_flag, model_key, model_path, shards  # noqa: E402
from benchmark import Benchmarks  # noqa: E402
from chat import Chat  # noqa: E402
from create_page import CreateChat  # noqa: E402
from image_page import Images  # noqa: E402
from connections import Connections  # noqa: E402
from schema import INKLING, INKLING_BELL, NOT_SHOWN, QWEN4, QWEN4_SAMPLING  # noqa: E402
from installer import (DFLASH, NO_WINDOW, POLY_SETTINGS, WINDOWS, Background, Discover, Readme, SetupRun, Welcome,  # noqa: E402
                       data_dir, graphics_cards, interrupt, is_install, managed_root, start_setup, venv_python)
from look import ACCENT, AMBER, GREEN, GREY, RED, InstalledModels, ModelList, RuntimeChanges, RuntimeRow, icon, style  # noqa: E402


def installations():
    settings = QSettings("polystrata", "manager")
    try:
        installs = [Path(t).parent for t in json.loads(POLY_SETTINGS.read_text()).get("installs", [])]
    except (OSError, ValueError, AttributeError, TypeError):
        installs = []
    home = Path.home()
    seen = set()
    for d in [os.environ.get("POLYSTRATA_DIR"), settings.value("root"), settings.value("existingRoot"),
              *installs, home / "PolyStrata", home / "polystrata", home / "models" / "PolyStrata",
              home / ".local" / "share" / "PolyStrata", managed_root()]:
        if d and is_install(path := Path(d).expanduser()) and (root := path.resolve()) not in seen:
            seen.add(root)
            yield root


def find_root():
    return next(installations(), None)


ROOT = find_root() or Path.home() / "PolyStrata"
TERM = ROOT / "terminal"
STUDIO = Path(__file__).resolve().parent             # this app’s own clone


def set_root(d):
    global ROOT, TERM
    settings = QSettings("polystrata", "manager")
    managed = managed_root()
    existing = ROOT if d == managed else d
    if existing != managed and is_install(existing):
        settings.setValue("existingRoot", str(existing))
    ROOT, TERM = Path(d), Path(d) / "terminal"
    settings.setValue("root", str(d))


UNIT = os.environ.get("POLYSTRATA_UNIT", "polystrata")     # the systemd user service models run as
SYSTEMD = bool(shutil.which("systemd-run"))         # else (Windows, Mac) the server is a background process
RUNTIMES = {r.NAME: r for r in (polystrata, strata, llamacpp)}
EVERY = {s.key: s for r in RUNTIMES.values() for _, ss in r.SECTIONS for s in ss}
PRESET_SKIP = {"cfg:aliases", "cfg:api_key"}      # one model's names, and a secret: never in a preset, kept on load
CONTROL_W = 196        # width of every setting's control, so they line up in one column
PRESETS = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericConfigLocation)) / "polystrata" / "presets"


# ---- config files

def configs(term=None):
    return polystrata.configs(term or TERM)


def label_of(p, c):
    return c.get("display_name") or c.get("model_name") or p.stem


def model_sub(c, label):
    m = model_path(c)
    if not m:
        return Path(str(c.get("exe") or "")).name
    files = [f for f in shards(m) if f.is_file()]
    q = QUANT_IN_NAME.search(Path(m).name)
    parts = [q[1] if q and q[1].lower() not in label.lower() else "",
             f"{sum(f.stat().st_size for f in files) / 1e9:.1f} GB" if files else "",
             "" if poly(c) or c.get("runtime") else Path(str(c.get("exe"))).name + " engine"]
    return " · ".join(x for x in parts if x)


def runtime(c):
    return RUNTIMES.get((c or {}).get("runtime"), polystrata)


def is_llama(c):
    return runtime(c) is llamacpp


def flag_lines(tokens):
    """Engine flags as text, one flag and its value per line."""
    lines = []
    for t in tokens:
        if t.startswith("--") or not lines:
            lines.append([t])
        else:
            lines[-1].append(t)
    return "\n".join(shlex.join(l) for l in lines)


def model_family(c):
    name = Path(model_path(c) or "").name
    # Keep fine-tunes and quantizations under the same base model.
    base = re.match(r"(.+?[-_ ]\d+(?:\.\d+)?B(?:[-_ ]A\d+(?:\.\d+)?B)?)(?=[-_. ])", name, re.I)
    return base[1] if base else c.get("arch") or QUANT_IN_NAME.sub("", name)


def context_limit(c):
    args = by_flag(effective_args(c) if runtime(c) is polystrata else c["args"])
    ctx = (args.get("--max-context") or args.get("--ctx-size") or args.get("--context") or [""])[-1]
    return int(ctx) if ctx.isdigit() else 0


def profile_context(c):
    limit = context_limit(c)
    return f"{limit:,} tokens" if limit else "Default context"


def model_missing(c):
    m = model_path(c)
    return [f for f in shards(m) if not f.is_file()] if m else []


def checked_runtimes(path, choices):
    """Ask the installed tools about this build without loading weights or creating profiles."""
    accepted = []
    for name in choices:
        try:
            if name == strata.NAME:
                if strata.accepts_gguf(path):
                    accepted.append(name)
                continue
            if name == polystrata.NAME:
                python = venv_python(ROOT)
                cmd = [python if python.is_file() else sys.executable, "-c",
                       "import setup, sys; setup.resolve_custom_gguf(sys.argv[1], check=True)", path]
            else:
                if not (tokenizer := llamacpp.tokenizer()):
                    continue
                cmd = [tokenizer, "-m", path, "-p", "test"]
            subprocess.run(cmd, cwd=TERM if name == polystrata.NAME else None, timeout=15, check=True,
                           stdin=subprocess.DEVNULL, capture_output=True, **NO_WINDOW)
            accepted.append(name)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            continue
    return accepted


def problems(c):
    """What stops this model from starting, in words."""
    out = [f"Model file not found: {f}" for f in model_missing(c)]
    if not Path(c.get("exe", "")).is_file():
        out.append("Install Strata under Runtimes." if runtime(c) is strata else
                   "Choose llama-server under Runtimes." if is_llama(c) else
                   f"Engine not found: {c.get('exe')}. Update PolyStrata to rebuild it.")
    if c.get("tokenizer") and not Path(c["tokenizer"]).exists():
        out.append(f"Tokenizer not found: {c['tokenizer']}. Run Update PolyStrata to prepare it again.")
    return out


def scan_roots():
    """The home folder and the drives a model may have moved to."""
    home = Path.home()
    if WINDOWS:
        return [home, *(Path(d.mountpoint) for d in psutil.disk_partitions() if Path(d.mountpoint).drive != home.drive)]
    return [home, *(Path(d) for d in ("/mnt", "/media", "/run/media", "/srv", "/Volumes"))]


SCAN_SKIP = {"node_modules", ".venv", "venv", "__pycache__", ".git", ".snapshots", "Trash"}
SCAN_HIDDEN = {".cache", "huggingface", ".lmstudio", "lm-studio"}     # hidden folders downloaders keep models in


def scan_gguf():
    """Model files in the home folder and on mounted drives, by name."""
    index = {}
    for top in scan_roots():
        for root, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d not in SCAN_SKIP and (not d.startswith(".") or d in SCAN_HIDDEN)]
            for f in files:
                if f.endswith((".gguf", ".strata")):
                    index.setdefault(f, []).append(Path(root) / f)
    return index


def pick(name, index, near=()):
    """The best complete copy of model file `name`: in a folder that holds other models first, then the shallowest."""
    ok = [p for p in index.get(name, []) if all(f.is_file() for f in shards(p))]
    return min(ok, key=lambda p: (p.parent not in near, len(p.parts)), default=None)


def gguf_meta(path):
    """A GGUF file's scalar metadata as {key: value}; arrays are skipped. {} if unreadable."""
    try:
        st = os.stat(path)
    except OSError:
        return {}
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _meta_cache:
        _meta_cache[key] = _read_meta(path)
    return _meta_cache[key]


_meta_cache = {}


def _read_meta(path):
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    meta = {}
    try:
        with open(path, "rb") as f:
            def read(t):
                return struct.unpack(fmt[t], f.read(size[t]))[0]

            def text():
                return f.read(read(10)).decode(errors="replace")

            if f.read(4) != b"GGUF":
                return meta
            f.read(4 + 8)                                   # version, tensor count
            for _ in range(read(10)):
                k, t = text(), read(4)
                if t == 8:
                    meta[k] = text()
                elif t == 9:                                # array: skipped (the tokenizer's are long)
                    at, n = read(4), read(10)
                    if at == 8:
                        for _ in range(n):
                            f.seek(read(10), 1)
                    else:
                        f.seek(size[at] * n, 1)
                else:
                    meta[k] = read(t)
    except (OSError, KeyError, struct.error):
        pass
    return meta


def gguf_value(path, suffix):
    """A metadata value of a GGUF file whose key ends with `suffix` (e.g. ".context_length"), or None."""
    return next((v for k, v in gguf_meta(path).items() if k.endswith(suffix)), None)


# llama.cpp's general.file_type numbers
FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
              12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
              19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
              26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
              36: "TQ1_0", 37: "TQ2_0"}


def model_info(model):
    """(label, value) pairs describing a model file, for the info box."""
    files = shards(model)
    meta = gguf_meta(files[0])
    if not meta:
        return []
    arch = meta.get("general.architecture", "")
    a = lambda k: meta.get(f"{arch}.{k}")
    q = QUANT_IN_NAME.search(files[0].name)
    quant = q.group(1) if q else FILE_TYPES.get(meta.get("general.file_type"), "")
    have = [f for f in files if f.exists()]
    disk = sum(f.stat().st_size for f in have) / 1e9
    experts = f"{a('expert_count')}, {a('expert_used_count')} used per token" if a("expert_count") else ""
    temp, top_p, top_k = (meta.get(f"general.sampling.{k}") for k in ("temp", "top_p", "top_k"))
    sampling = ", ".join(f"{n} {v:.3g}" for n, v in (("temp", temp), ("top-p", top_p), ("top-k", top_k))
                         if v is not None)
    rows = [
        ("Name", meta.get("general.name")),
        ("Architecture", arch),
        ("Size", meta.get("general.size_label")),
        ("Experts", experts),
        ("Layers", a("block_count")),
        ("Max context in file", f"{a('context_length'):,} tokens" if a("context_length") else ""),
        ("Quantization", quant),
        ("On disk", f"{disk:.1f} GB in {len(have)} file{'s' * (len(have) != 1)}"),
        ("Suggested sampling", sampling),
        ("Quantized by", meta.get("general.quantized_by")),
        ("License", meta.get("general.license")),
    ]
    return [(k, str(v)) for k, v in rows if v not in (None, "")]


def cpu_count(kind):
    """Threads on Intel hybrid CPUs' performance ("core") or efficiency ("atom") cores; 0 elsewhere."""
    try:
        text = Path(f"/sys/devices/cpu_{kind}/cpus").read_text().strip()
    except OSError:
        return 0
    return sum(int(b or a) - int(a) + 1 for a, _, b in (r.partition("-") for r in text.split(",")) if a)


def gpu_memory(index=0):
    """(used, total) VRAM in MiB of GPU `index`: NVIDIA via nvidia-smi, AMD via the amdgpu driver; None otherwise."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, **NO_WINDOW).stdout
        used, total = (int(x) for x in out.split(","))
        return used, total
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    devices = []                                    # AMD: in HIP's order (PolyStrata's numbers), integrated GPUs too
    try:
        for node in sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("[0-9]*"), key=lambda n: int(n.name)):
            props = dict(l.split(" ", 1) for l in (node / "properties").read_text().splitlines() if " " in l)
            if int(props.get("gfx_target_version", 0)) and int(props.get("simd_count", 0)):
                devices.append(Path(f"/sys/class/drm/renderD{props['drm_render_minor'].strip()}/device"))
        d = devices[index]
        return (int((d / "mem_info_vram_used").read_text()) >> 20, int((d / "mem_info_vram_total").read_text()) >> 20)
    except (IndexError, OSError, ValueError, KeyError):
        return None


def run_engine_help(c):
    """The engine's --help text for config c, or the error that kept it from running."""
    env = dict(os.environ)
    if c.get("lib_dirs"):
        var = "PATH" if WINDOWS else "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join([*map(str, c["lib_dirs"]), env.get(var, "")])
    try:
        r = subprocess.run([str(c["exe"]), "--help"], capture_output=True, text=True, timeout=20, env=env, **NO_WINDOW,
                           cwd=c.get("cwd") or str(STUDIO if is_llama(c) else TERM))
        return r.stdout + r.stderr
    except (OSError, KeyError, subprocess.TimeoutExpired) as e:
        return f"Couldn't run the engine: {e}"


@functools.cache
def engine_flags(c_json, mtime):
    """The flags the installed engine's --help names (None if it didn't run): settings it lacks are hidden.
    Cached per engine file and its modification time."""
    c = json.loads(c_json)
    help_text = run_engine_help(c)
    flags = set(re.findall(r"--[a-z0-9][a-z0-9-]*|int8k", help_text))
    kv = help_text.partition("--kv fmt")[2].partition("\n  --")[0]
    if "k8v4" in kv:
        flags.add("k8v4")
    if "2.0 auto on Metal" in help_text:
        flags.add("metal-draft-boost")
    if "Metal:" in help_text.partition("--kv-block-cache [N]")[2].split("\n")[0]:
        flags.add("metal-block-cache")
    if re.search(r"nvfp4 .*Apple Silicon Metal" if sys.platform == "darwin" else r"\bnvfp4\b", kv):
        flags.add("nvfp4")
    if "q8_0" in help_text.partition("--checkpoint-dtype")[2].partition("--")[0]:
        flags.add("checkpoint-q8")
    if "1/16 of RAM" in help_text.partition("--conversation-cache-min-free-mib")[2].partition("--")[0]:
        flags.add("scaled-free-ram")
    if sys.platform != "darwin" and not re.search(r"--basinkv-pool-mib .*CUDA", help_text):
        flags.discard("--basinkv-pool-mib")
    # These engine switches aren't listed in --help.
    if "--model" in flags and mtime is not None:
        try:
            with open(c["exe"], "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                if data.find(b"--trace-events") >= 0:
                    flags.add("--trace-events")
                if data.find(b"STRATA_POLY_SHARED_PREFIX_BIND") >= 0:
                    flags.add("shared-prefix-bind")
                # Older help omits Nano even when the binary has its cache implementations.
                if data.find(b"nemochonk-q8kv-") >= 0:
                    flags.add("nano-q8")
                if data.find(b"nemochonk:basinkv:") >= 0:
                    flags.add("nano-basin")
        except (OSError, ValueError):
            pass
    return frozenset(flags) if "--model" in flags else None


@functools.cache
def nvidia_sm(index):
    """CUDA compute capability of NVIDIA GPU `index` (8.9 = RTX 40 series), or None."""
    try:
        return float(subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=compute_cap", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=3, **NO_WINDOW).stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def context(c):
    """What the settings' defaults depend on: this machine, and the selected model (c may be None)."""
    if runtime(c) is not polystrata:
        return {"arch": gguf_value(model_path(c), "general.architecture")}
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    ctx = {"cpus": cpus, "p_threads": cpu_count("core"), "e_threads": cpu_count("atom"),
           "draft_vocab": str(TERM / "data" / "draft_vocab.bin"), "sm": nvidia_sm(int((c or {}).get("gpu") or 0))}
    if (mem := gpu_memory(int((c or {}).get("gpu") or 0))):
        ctx["vram_mib"] = mem[1]
    try:
        server = (TERM / "serve/server.py").read_bytes()
    except OSError:
        server = b""
    ctx["server_keys"] = {k for k in NEW_SERVER_KEYS if k[4:].encode() in server}
    ctx["auto_effort"] = b"_has_conversation_cache(cfg)" in server
    ctx["fixed_qwen4_effort"] = (poly(c) and b"def _is_qwen4_effort_config(" in server
                                 and "cfg:qwen4_same_prefix" not in ctx["server_keys"])
    ctx["explicit_preserve"] = b"preserve_thinking_configured" in server
    if c and (m := model_path(c)):
        files = [f for f in shards(m) if f.is_file()]
        ctx["model_mib"] = sum(f.stat().st_size for f in files) >> 20
        ctx["model_ctx"] = gguf_value(m, ".context_length") if files else None
        ctx["arch"] = (gguf_value(m, "general.architecture") if files else None) or c.get("arch")
        # free RAM as the engine sees it at load: what's free now plus what a running engine holds
        engine = Path(c.get("exe", "strata-poly")).name
        held = sum(q.info["memory_info"].rss for q in psutil.process_iter(["name", "memory_info"])
                   if q.info["name"] == engine and q.info["memory_info"])
        ctx["ram_free_mib"] = (psutil.virtual_memory().available + held) >> 20
    if c and poly(c):
        env = {**os.environ, **(c.get("env") or {})}
        ctx["prefix_bind_override"] = "STRATA_POLY_SHARED_PREFIX_BIND" in env
        ctx["max_vram"] = str(env.get("STRATA_MAX_VRAM_MIB") or "")
        if sys.platform == "darwin":
            ctx["ram_mib"] = psutil.virtual_memory().total >> 20
        for key in ("STRATA_RADIX_PREFIX", "STRATA_TRACE_EVENTS"):
            ctx[key] = "on" if str(env.get(key)).strip().lower() in ("1", "on", "yes", "true") else "off"
        if c.get("backend") in ("hip", "sycl"):
            ctx["sm"] = None
        if ctx.get("arch") in INKLING and (ctx["sm"] or sys.platform == "darwin"):
            try:
                ctx["inkling_bell"] = INKLING_BELL[4:].encode() in (TERM / "data/settings-register.json").read_bytes()
            except OSError:
                pass
        ctx["setup"] = parse_args(c.get("args_written"))[1]
        try:
            mtime = Path(c["exe"]).stat().st_mtime
        except (OSError, KeyError):
            mtime = None
        ctx["engine_flags"] = engine_flags(json.dumps({k: c.get(k) for k in ("exe", "lib_dirs", "cwd")}), mtime)
    return ctx


def write_config(p, c):
    shutil.copy2(p, p.with_name(p.name + ".bak"))
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(c, indent=1) + "\n")
    tmp.replace(p)


def repoint(p, c, new):
    """Point a config at its moved model (a move, not a hand edit: setup's own record changes too)."""
    moved = dict(zip(map(str, shards(model_path(c))), map(str, shards(new))))   # every file: --ple-gguf names shard 2
    for key in ("args", "args_written", "user_args"):
        if isinstance(c.get(key), list):
            c[key] = [moved.get(str(x), x) for x in c[key]]
    write_config(p, c)


# ---- reading pictures: the encoder setup's family tables name, and the "vision" entry setup writes for it

VISION_TABLES = r"""
import json, re, setup as S
fams = {}
for table in ("FAMILIES", "QWEN4_FAMILIES"):
    for f, d in getattr(S, table, {}).items():
        m = re.search(r"huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)/", d.get("mmproj_hf") or "")
        sha = d.get("sha256", {})
        if d.get("engine") == "poly" and m and d.get("mmproj") in sha:
            fams[f] = {"arch": d.get("arch"), "files": [n for n in sha if n != d["mmproj"]], "repo": m[1], "rev": m[2],
                       "mmproj": d["mmproj"], "size": sha[d["mmproj"]][0], "sha": sha[d["mmproj"]][1]}
print(json.dumps({"families": fams, "max_tokens": {k: v["max_tokens"] for k, v in S.VISION.items()},
                  "gpu_gb": S.POLY_VISION_GPU_GB, "threads_cap": S.VISION_THREADS_CAP}))
"""


def vision_tables(term):
    """Setup's tables, read again when setup.py changes (an update); a failed read is tried again next time."""
    try:
        key = (term, (Path(term) / "setup.py").stat().st_mtime)
    except OSError:
        return None
    if not _vision.get(key):
        try:
            out = subprocess.run([sys.executable, "-c", VISION_TABLES], cwd=term, capture_output=True, text=True,
                                 timeout=60, **NO_WINDOW).stdout
            _vision[key] = json.loads(out)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    return _vision[key]


_vision = {}


def vision_family(c, t):
    """The setup family whose picture encoder fits this model: the one whose files it is, else setup's first one of its
    architecture (a fine-tune of it). None where Studio leaves pictures to setup: other engines, AMD, Mac."""
    m, eng = model_path(c), Path(str(c.get("exe"))).parent
    try:
        build = json.loads((eng / "BUILD.json").read_text())
    except (OSError, ValueError):
        return None
    if not (t and m and poly(c)) or sys.platform == "darwin" or "hip" in (c.get("backend"), build.get("backend")):
        return None
    fams = t["families"]
    own = [f for f, d in fams.items() if Path(m).name in d["files"]]
    same = [f for f, d in fams.items() if d["arch"] and d["arch"] == c.get("arch")]
    return (own or same or [None])[0]


def vision_exe(c):
    return Path(c["exe"]).parent / ("strata-vision.exe" if WINDOWS else "strata-vision")


def find_encoder(d, cfgs):
    """The family's encoder file if it's already on disk: named by a model's config, or beside a model."""
    places = [Path(v["mmproj"]) for _, c in cfgs for k in ("vision", "vision_off")
              if isinstance(v := c.get(k), dict) and v.get("mmproj")]
    places += [Path(m).with_name(d["mmproj"]) for _, c in cfgs if (m := model_path(c))]
    return next((p for p in places if p.name == d["mmproj"] and p.is_file() and p.stat().st_size == d["size"]), None)


def vision_section(c, encoder, t):
    """The "vision" entry setup writes: the encoder on the GPU from setup's VRAM threshold up, else on the CPU."""
    g = c.get("gpu")
    mem = gpu_memory(g[0] if isinstance(g, list) else g or 0)
    gpu = bool(mem) and mem[1] / 1024 >= t["gpu_gb"]
    v = {"exe": str(vision_exe(c)), "mmproj": str(encoder), "model": model_path(c), "gpu": gpu,
         "max_tokens": t["max_tokens"]["gpu" if gpu else "cpu"]}
    if not gpu:
        v["threads"] = max(1, min((os.cpu_count() or 8) // 2, t["threads_cap"]))
    return v


NEW_SERVER_KEYS = {"cfg:script_filter", "cfg:thinking_max_codeblocks", "cfg:max_active_decode",
                   "cfg:min_answer_tokens", "cfg:exact_top_k", "cfg:qwen4_same_prefix",
                   "cfg:answer_room", "cfg:trace_events", "cfg:shared_prefix_bind",
                   "cfg:decode_quantum", "cfg:degenerate_loop_guard", "cfg:reasoning_loop_recovery", "cfg:preserve_thinking"}
def dflash_package(c, arch):
    model = model_path(c)
    if not model:
        return
    desc = f"{gguf_meta(model).get('general.name', '')} {Path(model).name}"
    name = re.sub("[^a-z0-9]", "", desc.lower())
    if is_llama(c):
        if arch == "muse-glimmer" and "museglimmer1530b" in name:
            return "glimmer-1.5-30b"
    elif poly(c):
        if arch in QWEN4 and "qwen435ba3b" in name:
            return "qwen4-dflash2"
        if arch in INKLING and "inkling2mini" in name:
            return "inkling-2-mini"


def dflash_method(model, path):
    draft = gguf_meta(path)
    if draft.get("general.architecture") != "dflash":
        raise ValueError("Choose a DFlash GGUF, not the main model.")
    width = gguf_value(model, ".embedding_length")
    if width and draft.get("dflash.embedding_length") != width:
        raise ValueError("The drafter's embedding size does not match this model.")
    return "draft-dflash2" if draft.get("dflash.selector_rank") else "draft-dflash"


# ---- the server: a systemd user service, so it outlives this window and an OOM kill hits only it; without systemd a
# background process that outlives it too, remembered by its PID and start time

def started():
    """{pid, created, config, at} of the background process this app started last, or {}."""
    return json.loads(QSettings("polystrata", "manager").value(f"server/{UNIT}", "{}"))


def remember(rec):
    QSettings("polystrata", "manager").setValue(f"server/{UNIT}", json.dumps(rec))


def server_out():
    """Where the background server's own output goes (with systemd: the journal)."""
    return TERM / f"{UNIT}.out.log"


def alive(rec):
    try:
        return abs(psutil.Process(rec["pid"]).create_time() - rec["created"]) < 1     # not another process on a reused PID
    except (psutil.Error, KeyError):
        return False


def service():
    """(state, config file name, when the state last changed, server PID or None) of the app's service."""
    rec = started()
    if not SYSTEMD or rec.get("instance"):
        if not rec:
            return "inactive", None, [], None
        # it only ends by our Stop, which forgets it: gone without that is a crash or a failed start
        return ("active" if alive(rec) else "failed", rec["config"], [time.strftime("%H:%M", time.localtime(rec["at"]))],
                rec["pid"])
    r = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "ActiveState", "-p", "Description",
                        "-p", "StateChangeTimestamp", "-p", "MainPID"], capture_output=True, text=True)
    props = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    desc = props.get("Description", "")
    name = None
    for prefix in ("PolyStrata ", "PolyStudio llama.cpp "):
        if desc.startswith(prefix):
            name = desc[len(prefix):]
            break
    return (props.get("ActiveState", "inactive"), name,
            props.get("StateChangeTimestamp", "").split(" ")[2:3], int(props.get("MainPID") or 0) or None)


def since(pid):
    """When a process started, or None."""
    try:
        return psutil.Process(pid).create_time() if pid else None
    except psutil.Error:
        return None


def outside_server():
    """(pid, config file name) of a PolyStrata server started outside this app (terminal, setup.sh), if any."""
    for q in psutil.process_iter(["pid", "cmdline"]):
        a = q.info["cmdline"] or []
        if "--config" in a[:-1] and any(x.replace("\\", "/").endswith("serve/server.py") or x == "serve.server" for x in a):
            path = Path(a[a.index("--config") + 1])
            if path.parent == TERM or (not path.is_absolute() and path.name.startswith("strata-")):
                return q.info["pid"], path.name
    return None


def get_json(port, path, key=None, *, post=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Authorization": f"Bearer {key}"} if key else {})
    if post:
        req.add_header("Content-Type", "application/json")
        req.data = b"{}"
    try:
        with urllib.request.urlopen(req, timeout=10 if post else 0.5) as r:
            return json.load(r)
    except (OSError, ValueError):
        if post:
            raise
        return None


def port_in_use(port):
    with socket.socket() as sock:
        if not WINDOWS:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def studio_changes():
    updates.git(STUDIO, "fetch", "-q")
    if status := updates.checkout_status(STUDIO, "@{u}", "upstream"):
        return status, ""
    return "Update available", updates.git(STUDIO, "log", "--format=%s", "HEAD..@{u}")


def update_status(label, version, status):
    label.setToolTip(version)
    display = re.sub(r"-(\d+)-g[0-9a-f]+(?= ·|$)", r" + \1 commits", version).replace(" + 1 commits", " + 1 commit")
    if version not in ("Not installed", "Version unknown"):
        display = f"Installed {display}"
    color = GREEN if status == "Up to date" else ACCENT if status.startswith("Update available") else GREY
    label.setText(f"{html.escape(display)} &nbsp; <span style='color:{color}'>{html.escape(status)}</span>")


def studio_code():
    """This app's own files as they are on disk: when they differ from the ones it started with, it runs old code."""
    return {p.name: p.stat().st_mtime_ns for p in STUDIO.glob("*.py")}


STUDIO_CODE = studio_code()


def lan_address():
    """This machine's address on the local network (no packet is sent), or None."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
            sk.connect(("192.0.2.1", 9))
            return sk.getsockname()[0]
    except OSError:
        return None


def open_in_file_explorer(path):
    """Show `path` in the system file explorer (selecting it when supported), or open its folder."""
    p = Path(path)
    if WINDOWS:
        if p.exists():
            subprocess.Popen(["explorer", f"/select,{os.path.normpath(p)}"])
            return
    elif sys.platform == "darwin":
        if p.exists():
            subprocess.Popen(["open", "-R", str(p)])
            return
    elif p.exists():
        try:
            from PyQt6.QtDBus import QDBusConnection, QDBusInterface, QDBusMessage
            iface = QDBusInterface("org.freedesktop.FileManager1", "/org/freedesktop/FileManager1",
                                   "org.freedesktop.FileManager1", QDBusConnection.sessionBus())
            if iface.isValid():
                reply = iface.call("ShowItems", [QUrl.fromLocalFile(str(p)).toString()], "")
                if reply.type() != QDBusMessage.MessageType.ErrorMessage:
                    return
        except Exception:
            pass
    if p.parent.is_dir():
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.parent)))


# ---- settings widgets: one compact line per setting, details on hover or click (LM Studio style)

class Row(QFrame):
    """One setting: name, control, reset; the explanation, default and recommendation fold out below it.
    Highlighted when it differs from the default; a suggested value button shows when it differs from that."""

    def __init__(self, s, on_change, ctx):
        super().__init__(objectName="row")
        self.s, self.on_change, self.t = s, on_change, {}
        self.title = QLabel(s.label, objectName="rowtitle", wordWrap=True)
        if s.kind in ("flag", "noflag"):
            self.w = QCheckBox()
            self.w.toggled.connect(self.changed)
        elif s.kind in ("choice", "cbool"):
            self.w = QComboBox()                         # filled in by apply()
            self.w.currentIndexChanged.connect(self.changed)
        elif s.kind == "slider":
            self.slider = QSlider(Qt.Orientation.Horizontal, pageStep=1)
            self.spin = QSpinBox(buttonSymbols=QSpinBox.ButtonSymbols.NoButtons, alignment=Qt.AlignmentFlag.AlignCenter)
            self.spin.setFixedWidth(44)
            self.slider.valueChanged.connect(self.spin.setValue)
            self.spin.valueChanged.connect(self.slider.setValue)
            self.slider.valueChanged.connect(self.changed)
            self.w = QWidget()
            h = QHBoxLayout(self.w)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(self.slider, 1)
            h.addWidget(self.spin)
        else:
            self.w = QLineEdit()
            if s.kind == "int":
                self.w.setValidator(QIntValidator())
            elif s.kind == "float":
                v = QDoubleValidator()
                v.setNotation(QDoubleValidator.Notation.StandardNotation)
                self.w.setValidator(v)
            elif s.key == "--gpu-layers":
                self.w.setValidator(QRegularExpressionValidator(QRegularExpression(r"auto|all|[0-9]{0,6}")))
            self.w.textChanged.connect(self.changed)
        if s.kind not in ("flag", "noflag"):
            self.w.setMinimumWidth(128)
            self.w.setMaximumWidth(CONTROL_W)
            self.w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.reset_btn = QToolButton(icon=icon("reset", ACCENT), toolTip="Back to the default", objectName="reset")
        self.reset_btn.setAccessibleName(f"Reset {s.label} to default")
        self.reset_btn.clicked.connect(lambda: self.set(None))
        keep = self.reset_btn.sizePolicy()
        keep.setRetainSizeWhenHidden(True)              # controls stay lined up whether or not a row has a reset
        self.reset_btn.setSizePolicy(keep)
        self.info = QToolButton(objectName="info", checkable=True, toolTip="Explanation")
        self.info.setAccessibleName(f"Explain {s.label}")
        self.info.toggled.connect(self.fold)
        self.rec_btn = QPushButton("Use recommended", objectName="userec")
        self.rec_btn.clicked.connect(self.use_recommended)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)
        top.addWidget(self.info)
        name = QVBoxLayout()
        name.setSpacing(0)
        name.addWidget(self.title)
        name.addWidget(self.rec_btn, 0, Qt.AlignmentFlag.AlignLeft)
        top.addLayout(name, 1)
        if s.kind in ("flag", "noflag"):
            top.addWidget(self.w)
        else:
            top.addWidget(self.w, 1)
        top.addWidget(self.reset_btn)

        self.details = QWidget()
        d = QVBoxLayout(self.details)
        d.setContentsMargins(22, 0, 4, 4)
        d.setSpacing(3)
        self.flag_lbl = QLabel(s.key if s.key.startswith("--") else s.key.replace("cfg:", "config: ")
                               .replace("sampling:", "sampling: "), objectName="flag")
        self.help_lbl, self.rec_lbl = QLabel(objectName="help", wordWrap=True), QLabel(objectName="rec", wordWrap=True)
        for wdg in (self.flag_lbl, self.help_lbl):
            d.addWidget(wdg)
        self.details.hide()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(3, 4, 5, 4)
        outer.setSpacing(3)
        outer.addLayout(top)
        outer.addWidget(self.details)
        self.rec_lbl.setContentsMargins(22, 0, 4, 4)
        outer.addWidget(self.rec_lbl)
        self.filtered = False
        self.apply(ctx)

    def mousePressEvent(self, e):                       # a click on the name folds the explanation out or in
        self.info.toggle()

    def fold(self, on):
        self.info.setIcon(icon("down" if on else "right", GREY))
        self.details.setVisible(on)
        self.rec_lbl.setVisible(bool(self.rec_lbl.text()) and (on or self.filtered))

    def apply(self, ctx):
        """Fill in the texts that depend on the machine and the model (schema fields may be functions of ctx)."""
        s = self.s
        self.t = {k: (v(ctx) if callable(v) else v) for k, v in
                  (("default", s.default), ("help", s.help), ("rec", s.rec), ("rec_value", s.rec_value), ("lo", s.lo),
                   ("hi", s.hi))}
        known = ctx.get("engine_flags")
        self.fits = (not s.models or ctx.get("arch") in s.models) and (known is None or not s.key.startswith("--")
                                                                        or s.key in known)
        if s.key == "--batch-mtp" and known is not None and "--batch-mtp-max-seqs" not in known:
            self.fits = False  # older builds only understand the bare switch
        if sys.platform == "darwin" and s.key in ("--draft-head-q4", "--draft-screen", "--kv-resident"):
            self.fits = False
        if sys.platform == "darwin" and s.key in ("--kv-block-cache", "--kv-block-stage-above") and "metal-block-cache" not in (known or ()):
            self.fits = False
        if s.key == "--hc-fp8" and (ctx.get("sm") or 0) < 8.9:
            self.fits = False
        if s.key == "--disable-wddm-cliff-cap" and not (WINDOWS and ctx.get("sm")):
            self.fits = False
        if s.key == "--basinkv-pool-mib" and sys.platform != "darwin" and not ctx.get("sm"):
            self.fits = False
        if ctx.get("arch") == "nemochonk" and s.key.startswith("--basinkv") and "nano-basin" not in (known or ()):
            self.fits = False
        if s.key == INKLING_BELL:
            self.fits = self.fits and ctx.get("inkling_bell", False)
        if s.key in NEW_SERVER_KEYS:
            self.fits = self.fits and s.key in ctx.get("server_keys", ())
        if s.key == "cfg:trace_events" and "--trace-events" not in (known or ()):
            self.fits = False
        if s.key == "cfg:shared_prefix_bind" and ("shared-prefix-bind" not in (known or ()) or ctx.get("prefix_bind_override")):
            self.fits = False
        d = self.t["default"]
        if s.kind in ("choice", "cbool"):     # refilled: a value set() added for the last model must not linger
            self.w.blockSignals(True)
            self.w.clear()
            self.w.addItem(f"Default ({d})")
            self.w.addItems(s.choices(ctx) if callable(s.choices) else s.choices or ("on", "off"))
            self.w.blockSignals(False)
        elif s.kind == "slider":
            for w in (self.slider, self.spin):
                w.blockSignals(True)
                w.setRange(self.t["lo"], self.t["hi"])
                w.blockSignals(False)
        elif s.kind not in ("flag", "noflag"):
            self.w.setPlaceholderText(str(d))
        default = "Engine default" if s.key.startswith(("--", "env:")) else "Server default"
        if polystrata.ALL.get(s.key) is not s:
            default = "Default"
        notes = [self.t["help"], f"<b>{default}</b> · {d}"]
        self.reference = ""
        if ctx.get("arch") in QWEN4 and s.key in QWEN4_SAMPLING:
            self.reference = f"Qwen4 model card · {QWEN4_SAMPLING[s.key]}"
        setup = ctx.get("setup", {})
        if s.key in ("--kv", "--max-context", "--attn-requant", "--loop-bf16", "--tail-skip") and s.key in setup:
            self.reference = f"Last PolyStrata setup · {setup[s.key]}"
        self.help_lbl.setText("<br>".join(notes))
        self.base_rec = self.t["rec"], self.t["rec_value"], "Studio"
        self.show_recommendation()
        self.set(None)
        self.changed()

    def show_recommendation(self, override=None):
        self.t["rec"], self.t["rec_value"], self.source = override or self.base_rec
        advice = f"{self.source} · {self.t['rec']}" if self.t["rec"] else ""
        if self.reference:
            advice = f"{self.reference}\n{advice}"
        self.rec_lbl.setText(advice)
        self.fold(self.info.isChecked())
        tip = f"<p><b>{self.s.label}</b></p><p>{self.help_lbl.text()}</p>"
        if advice:
            tip += "<p>" + advice.replace("\n", "<br>") + "</p>"
        self.title.setToolTip(tip)
        self.w.setToolTip(tip)
        self.rec_btn.setText(f"Use {self.source} value")
        self.rec_btn.setToolTip(advice)
        self.rec_btn.setVisible(self.off_rec())

    def get(self):
        """None = default (not stored), True = flag present, else the text."""
        k = self.s.kind
        if k == "flag":
            return True if self.w.isChecked() else None
        if k == "noflag":
            return None if self.w.isChecked() else True
        if k in ("choice", "cbool"):
            return self.w.currentText() if self.w.currentIndex() > 0 else None
        if k == "slider":
            v = self.slider.value()
            return None if v == int(self.t["default"]) else str(v)
        return self.w.text().strip() or None

    def set(self, v):
        k = self.s.kind
        if k == "flag":
            self.w.setChecked(v is True)
        elif k == "noflag":
            self.w.setChecked(v is not True)
        elif k in ("choice", "cbool"):
            if v is not None and self.w.findText(str(v)) < 0:
                self.w.addItem(str(v))                      # a value this list doesn't name: kept, not dropped on save
            self.w.setCurrentIndex(self.w.findText(str(v)) if v is not None else 0)
        elif k == "slider":
            if v is not None and int(v) > self.slider.maximum():
                self.slider.setMaximum(int(v))              # a config from a bigger machine: kept as it is
                self.spin.setMaximum(int(v))
            self.slider.setValue(int(self.t["default"]) if v is None else max(int(v), self.t["lo"]))
        else:
            self.w.setText("" if v is None else str(v))

    def recommended(self):
        rv = self.t["rec_value"]
        if not rv:
            return None
        return None if rv == "default" else (True if self.s.kind == "flag" else rv)

    def use_recommended(self):
        self.set(self.recommended())

    def is_changed(self):
        return self.get() is not None

    def off_rec(self):
        return self.fits and bool(self.t["rec_value"]) and self.get() != self.recommended()

    def changed(self):
        on = self.is_changed()
        for w in (self, self.title):
            w.setProperty("changed", on)
            w.style().unpolish(w)
            w.style().polish(w)
        self.reset_btn.setVisible(on)
        self.rec_btn.setVisible(self.off_rec())
        self.on_change()

    def matches(self, text):
        t = text.lower()
        return not t or any(t in str(x).lower() for x in (self.s.label, self.s.key, self.t["help"], self.rec_lbl.text()))


class Section(QWidget):
    def __init__(self, title, settings, on_change, ctx):
        super().__init__()
        self.head = QToolButton(text=title, objectName="section", checkable=True, checked=True)
        self.head.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.head.toggled.connect(lambda _: self.filter(*self.last))
        self.badge = QLabel(objectName="badge")
        head = QHBoxLayout()
        head.setContentsMargins(0, 6, 0, 0)
        head.addWidget(self.head)
        head.addWidget(self.badge)
        head.addWidget(rule(), 1)
        self.rows = [Row(s, on_change, ctx) for s in settings]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        lay.addLayout(head)
        for r in self.rows:
            lay.addWidget(r)
        self.last = ("", False, False, False, True)

    def filter(self, text, advanced, only_changed, only_off_rec, engine=True):
        previous = self.last[0]
        if text and not previous:
            self.before_search = self.head.isChecked()
        if text != previous or (only_off_rec and not self.last[3] and any(r.off_rec() for r in self.rows)):
            self.head.blockSignals(True)
            self.head.setChecked(self.before_search if previous and not text else True)
            self.head.blockSignals(False)
        self.last = (text, advanced, only_changed, only_off_rec, engine)
        n = sum(r.is_changed() for r in self.rows)
        open_ = self.head.isChecked()
        self.head.setIcon(icon("down" if open_ else "right"))
        self.badge.setText(f"{n} changed")
        self.badge.setVisible(bool(n) and not only_off_rec)
        shown = 0
        for r in self.rows:
            vis = (r.fits or r.is_changed()) and r.matches(text) \
                and (advanced or not r.s.advanced or r.is_changed() or r.off_rec() or bool(text)) \
                and (not only_changed or r.is_changed()) and (not only_off_rec or r.off_rec()) \
                and (engine or not r.s.key.startswith(("--", "env:")))
            # A cleared numeric field can be invalid until the next keystroke.
            if isinstance(r.w, QLineEdit) and r.w.hasFocus() and not r.isHidden():
                vis = True
            if r.filtered != only_off_rec:
                r.filtered = only_off_rec
                r.fold(r.info.isChecked())
            r.setVisible(open_ and vis)
            shown += vis
        self.setVisible(shown > 0)


def bar_row(name):
    """A labelled usage bar: (layout, bar, value label)."""
    bar = QProgressBar(textVisible=False, maximum=1000, objectName="meter")
    bar.setFixedHeight(6)
    value = QLabel(objectName="meter")
    lay = QGridLayout()
    lay.setContentsMargins(10, 12, 10, 0)
    lay.setVerticalSpacing(5)
    lay.addWidget(QLabel(name, objectName="caption"), 0, 0)
    lay.addWidget(value, 0, 1, Qt.AlignmentFlag.AlignRight)
    lay.addWidget(bar, 1, 0, 1, 2)
    return lay, bar, value


def rule():
    return QFrame(objectName="rule")


def pane(name, *layouts_or_widgets):
    f = QFrame(objectName=name)
    lay = QVBoxLayout(f)
    lay.setContentsMargins(20, 18, 20, 18)
    lay.setSpacing(12)
    for x in layouts_or_widgets:
        (lay.addLayout if isinstance(x, QLayout) else lay.addWidget)(x)
    return f, lay


class FilterButton(QPushButton):
    def __init__(self, text):
        super().__init__(text, objectName="filter", checkable=True, focusPolicy=Qt.FocusPolicy.TabFocus,
                         cursor=Qt.CursorShape.PointingHandCursor)

    def hitButton(self, pos):
        return self.rect().contains(pos)  # Include the transparent margin.


class Manager(QWidget):
    def __init__(self, benchmarks=None):
        super().__init__(objectName="root")
        self.setWindowTitle("PolyStudio")
        self.resize(self.screen().availableGeometry().size().boundedTo(QSize(1440, 900)))
        self.cfgs, self.proc, self.loaded, self.loading, self.cur = [], None, None, False, None
        self.srv, self.started_at = {}, None
        self.strata_report = None
        self.launching = None
        self.close_after_cancel = False
        self.scanning, self.scanned_for, self.mounts, self.checking = False, None, "", False
        self.background = Background()                      # model file search and update check, off the UI thread
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)

        # Library and server controls
        self.models = InstalledModels()
        self.models.model().rowsMoved.connect(self.remember_models)
        self.models.currentRowChanged.connect(self.select_model)
        self.start_btn = QPushButton("Start", objectName="primary")
        self.stop_btn, self.chat_btn = QPushButton("Stop"), QPushButton("Open chat")
        self.start_btn.setIcon(icon("start", "#17191a"))
        self.stop_btn.setIcon(icon("stop"))
        self.chat_btn.setIcon(icon("chat"))
        self.connect_btn = QPushButton(icon("connect"), "Connect to apps")
        self.connect_btn.clicked.connect(self.connect_apps)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.chat = self.chat_view = None
        self.chat_url = None
        self.chat_btn.clicked.connect(lambda: self.open_chat(browser=self.pages.currentWidget() is self.chat_view))
        self.flushing = False
        self.flush_btn = QPushButton("Save chat cache to disk")
        self.flush_btn.setToolTip("Save completed chats in the running model’s configured cache folders. "
                                  "Active replies can be skipped. Cache files contain private conversation data.")
        self.flush_btn.clicked.connect(self.flush_cache)
        run = QHBoxLayout()
        run.addWidget(self.start_btn)
        run.addWidget(self.stop_btn)
        self.cancel_launch = QPushButton("Cancel")
        self.cancel_launch.clicked.connect(self.cancel_strata)
        run.addWidget(self.cancel_launch)
        self.back_btn = QPushButton("Back")
        self.back_btn.setToolTip("Back to My models")
        self.back_btn.clicked.connect(lambda: self.pages.setCurrentIndex(0))
        self.back_btn.hide()
        run.addWidget(self.back_btn)
        run.addWidget(self.chat_btn)
        run.addWidget(self.connect_btn)
        self.remove_btn = QToolButton(icon=icon("remove"), toolTip="Remove selected model from list", objectName="info")
        self.remove_btn.clicked.connect(self.remove_model)
        self.remove_btn.setAccessibleName(self.remove_btn.toolTip())
        logo = QLabel()
        logo.setPixmap(QIcon(str(Path(__file__).resolve().with_name("polystudio.svg"))).pixmap(32, 32))
        self.brand = QWidget()
        brand = QHBoxLayout(self.brand)
        brand.setContentsMargins(0, 0, 0, 0)
        brand.setSpacing(11)
        brand.addWidget(logo)
        brand.addWidget(QLabel('Poly<span style="font-weight:400">Studio</span>', objectName="brand"), 1)
        self.nav = []                                   # the pages, always reachable from the sidebar
        pages = (("library", "My models"), ("download", "Download models"), ("benchmark", "Benchmarks"),
                 ("runtime", "Runtimes"), ("create", "Create"), ("images", "Images"))
        for i, (symbol, text) in enumerate(pages):
            b = QPushButton(icon(symbol), "  " + text, objectName="nav",
                            checkable=True, autoExclusive=True, checked=i == 0,
                            cursor=Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _, i=i: self.show_discover() if i == 1 else self.pages.setCurrentIndex(i))
            self.nav.append(b)
        self.studio_btn = QPushButton("PolyStudio", objectName="studioVersion", cursor=Qt.CursorShape.PointingHandCursor)
        self.studio_btn.setToolTip("PolyStudio version and updates")
        self.studio_btn.clicked.connect(lambda: self.studio_dialog.open())
        self.installed = QLabel(objectName="caption")
        library = QHBoxLayout()
        library.setContentsMargins(10, 12, 6, 2)
        library.addWidget(self.installed, 1)
        library.addWidget(self.remove_btn)
        ram_lay, self.ram_bar, self.ram_val = bar_row("RAM")
        vram_lay, self.vram_bar, self.vram_val = bar_row("VRAM")
        self.images = Images(self)
        self.images.sidebar.hide()
        self.create = CreateChat(self, self.images)
        self.library, local = pane("sidebarModels", library, self.models, self.flush_btn)
        local.setContentsMargins(0, 0, 0, 0)
        local.setSpacing(5)
        side, side_lay = pane("sidebar", *self.nav, self.library, self.images.sidebar, rule(), ram_lay, vram_lay,
                             rule(), self.studio_btn)
        side_lay.setContentsMargins(12, 18, 12, 18)
        side_lay.setSpacing(5)
        self.sidebar = side
        self.models.itemClicked.connect(lambda _: self.pages.setCurrentIndex(0))
        self.models.menu_requested.connect(self.model_menu)

        top = QFrame(objectName="top")
        self.header = header = QHBoxLayout(top)
        header.setSpacing(10)
        header.addWidget(self.brand)
        self.server_controls = QWidget()
        header.addWidget(self.server_controls, 1)
        header.addWidget(self.images.toolbar, 1)
        self.images.toolbar.hide()
        header = QHBoxLayout(self.server_controls)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        self.chip = QLabel(objectName="chip", accessibleName="Server state")
        self.chip.setFixedSize(8, 8)
        header.addWidget(self.chip)
        self.status = QLabel(wordWrap=True, objectName="status")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        header.addWidget(self.status, 1)
        header.addLayout(run)
        self.mem = QLabel()                                 # plain-text copy of the meters (tests, screen readers)
        self.mem.hide()
        self.notice = QLabel(wordWrap=True, objectName="rec")
        self.notice.hide()
        self.problem = QFrame(objectName="problem")
        self.problem_text = QLabel(wordWrap=True)
        self.problem_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.rescan_btn, self.locate_btn = QPushButton("Search again"), QPushButton("Find model file…")
        self.rescan_btn.clicked.connect(self.start_scan)
        self.locate_btn.clicked.connect(self.locate)
        pb = QHBoxLayout()
        pb.addWidget(self.rescan_btn)
        pb.addWidget(self.locate_btn)
        pb.addStretch()
        pl = QVBoxLayout(self.problem)
        pl.addWidget(self.problem_text)
        pl.addLayout(pb)
        self.server_log, self.setup_log = QPlainTextEdit(readOnly=True), QPlainTextEdit(readOnly=True)
        for w in (self.server_log, self.setup_log):
            w.setFont(mono)
        self.tabs = QTabWidget(documentMode=True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.addTab(self.server_log, "Server log")
        self.tabs.addTab(self.setup_log, "Activity")
        self.server_log.setPlaceholderText("Server output will appear here.")
        self.setup_log.setPlaceholderText("Downloads, runtime setup and updates will appear here.")
        self.meta_grid = QGridLayout()
        self.meta_grid.setHorizontalSpacing(16)
        self.meta_grid.setVerticalSpacing(9)
        self.meta_grid.setColumnStretch(1, 1)
        self.model_info = QWidget()
        info_lay = QVBoxLayout(self.model_info)
        info_lay.setContentsMargins(0, 0, 0, 0)
        info_lay.setSpacing(6)
        self.model_title = QLabel(objectName="modelTitle", wordWrap=True)
        self.model_file = QLabel(objectName="file", wordWrap=True)
        for label in (self.model_title, self.model_file):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        info_lay.addWidget(self.model_title)
        runtime_row = QHBoxLayout()
        runtime_row.setContentsMargins(0, 6, 0, 4)
        runtime_row.addWidget(QLabel("Runtime", objectName="caption"))
        self.runtime_name = QLabel()
        runtime_row.addWidget(self.runtime_name)
        choices = QHBoxLayout()
        choices.setSpacing(0)
        self.runtime_buttons = {}
        for name in RUNTIMES:
            button = QPushButton(name, checkable=True, objectName="contextMode")
            button.setToolTip(f"Edit this model’s {name} settings. Start the model to use them.")
            button.clicked.connect(lambda _, name=name: self.choose_config(self.cards[self.cur].runtimes[name]))
            self.runtime_buttons[name] = button
            choices.addWidget(button)
        runtime_row.addLayout(choices)
        self.add_runtime = QPushButton(objectName="linkbtn")
        self.add_runtime.clicked.connect(self.add_configuration)
        runtime_row.addWidget(self.add_runtime)
        runtime_row.addStretch()
        info_lay.addLayout(runtime_row)
        self.profile = QComboBox(objectName="profile", accessibleName="Configuration for this runtime")
        self.profile.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.profile.activated.connect(lambda i: self.choose_config(self.profile.itemData(i)))
        info_lay.addWidget(self.profile)
        self.open_folder_btn = QPushButton(icon("folder"), " Show in folder", objectName="small")
        self.open_folder_btn.clicked.connect(self.open_model_folder)
        model_head = QHBoxLayout()
        model_head.addWidget(QLabel("Model details", objectName="caption"), 1)
        model_head.addWidget(self.open_folder_btn)
        self.info_scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        self.info_scroll.setWidget(self.model_info)
        self.vsplit = QSplitter(Qt.Orientation.Vertical, childrenCollapsible=False, objectName="logsplit")
        self.vsplit.setHandleWidth(8)
        self.vsplit.addWidget(self.info_scroll)
        self.vsplit.addWidget(self.tabs)
        self.vsplit.setStretchFactor(0, 1)                  # window growth goes to the info, not the log
        self.vsplit.setSizes([600, 190])
        self.log_toggle = QToolButton(checkable=True, objectName="info")
        self.tabs.setCornerWidget(self.log_toggle)
        self.log_toggle.toggled.connect(self.expand_logs)
        self.tabs.tabBarClicked.connect(lambda _: self.log_toggle.setChecked(True))
        for log in (self.server_log, self.setup_log):
            log.textChanged.connect(self.first_output)
        centre, centre_lay = pane("center", self.mem, self.notice, self.problem, self.vsplit)
        centre_lay.setStretchFactor(self.vsplit, 1)

        self.pictures = QCheckBox("Reads pictures")
        self.pictures.clicked.connect(self.toggle_pictures)
        self.pictures_note = QLabel(wordWrap=True, objectName="help")
        self.pictures_run = SetupRun(self.setup_log)
        self.pictures_run.hide()
        self.pictures_run.finished.connect(self.pictures_done)
        self.pictures_undo = None                       # the config given a "vision" entry the running download/compile must back
        self.pictures_box = QWidget()
        pic_lay = QVBoxLayout(self.pictures_box)
        pic_lay.setContentsMargins(0, 4, 0, 4)
        for w in (self.pictures, self.pictures_note, self.pictures_run):
            pic_lay.addWidget(w)
        info_lay.addWidget(self.pictures_box)
        self.draft_run = SetupRun(self.setup_log, "DFlash")
        self.draft_run.hide()
        self.draft_run.finished.connect(self.draft_done)
        info_lay.addWidget(self.draft_run)
        info_lay.addLayout(model_head)
        info_lay.addLayout(self.meta_grid)
        info_lay.addSpacing(4)
        info_lay.addWidget(self.model_file)
        info_lay.addStretch()

        # Settings
        self.restart_box = QFrame(objectName="restartbox")
        self.restart_text = QLabel(wordWrap=True)
        self.restart_btn = QPushButton(objectName="primary")
        self.restart_btn.clicked.connect(self.restart)
        rb = QHBoxLayout(self.restart_box)
        rb.setContentsMargins(10, 6, 6, 6)
        rb.addWidget(self.restart_text, 1)
        rb.addWidget(self.restart_btn)
        self.restart_box.hide()
        self.search = QLineEdit(placeholderText="Search settings    Ctrl+F", clearButtonEnabled=True)
        self.search.addAction(icon("search", GREY), QLineEdit.ActionPosition.LeadingPosition)
        settings_head = QHBoxLayout()
        self.settings_title = QLabel(objectName="title")
        settings_head.addWidget(self.settings_title, 1)
        self.tune_btn = QPushButton("Tune", objectName="small")
        self.tune_btn.clicked.connect(self.tune)
        settings_head.addWidget(self.tune_btn)
        self.draft_btn = QPushButton("DFlash", objectName="small")
        self.draft_menu = QMenu(self.draft_btn)
        self.draft_menu.aboutToShow.connect(self.draft_options)
        self.draft_btn.setMenu(self.draft_menu)
        settings_head.addWidget(self.draft_btn)
        settings_head.addWidget(self.search, 1)
        self.advanced = FilterButton("Advanced")
        self.only_changed = FilterButton("Changed")
        self.only_changed.setToolTip("Show settings that differ from their defaults, including saved values.")
        self.off_count = 0
        self.only_off_rec = FilterButton("Not recommended")
        self.only_off_rec.setToolTip("Compare this configuration with the suggested settings for this model.")
        self.describe = FilterButton("Descriptions")
        self.search.textChanged.connect(self.refilter)
        toggles = QHBoxLayout()
        toggles.setSpacing(0)
        for w in (self.advanced, self.only_changed, self.only_off_rec):
            w.toggled.connect(self.refilter)
            toggles.addWidget(w)
        self.filter_divider = QFrame(objectName="filterDivider")
        self.filter_divider.setFixedSize(1, 18)
        toggles.addSpacing(6)
        toggles.addWidget(self.filter_divider)
        toggles.addSpacing(6)
        toggles.addWidget(self.describe)
        toggles.addStretch()
        self.summary = QLabel(objectName="muted", wordWrap=True)
        initial = context(None)
        self.runtime_sections = {r: [Section(t, ss, self.on_change, initial) for t, ss in r.SECTIONS]
                                 for r in RUNTIMES.values()}
        body = QVBoxLayout()
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(6)
        self.no_match = QLabel(wordWrap=True, objectName="muted")
        self.no_match.hide()
        body.addWidget(self.no_match)
        for sections in self.runtime_sections.values():
            for sec in sections:
                body.addWidget(sec)
        self.use_runtime(polystrata)
        self.extra_flags = QWidget()
        extra = QVBoxLayout(self.extra_flags)
        extra.setContentsMargins(0, 8, 0, 0)
        body.addWidget(self.extra_flags)
        self.other_caption = QLabel("Other engine flags", objectName="caption")
        engine_help = QPushButton("Show runtime flags", objectName="small")
        engine_help.clicked.connect(self.engine_help)
        cap = QHBoxLayout()
        cap.addWidget(self.other_caption, 1)
        cap.addWidget(engine_help)
        extra.addLayout(cap)
        self.other_note = QLabel(wordWrap=True, objectName="help")
        extra.addWidget(self.other_note)
        self.other = QPlainTextEdit(placeholderText="Flags this list doesn't cover, one per line, e.g. --some-flag 4")
        self.other.setFont(mono)
        self.other.setMinimumHeight(70)
        self.other.textChanged.connect(self.on_change)
        extra.addWidget(self.other)
        self.not_shown = QLabel(NOT_SHOWN, wordWrap=True, objectName="help")
        extra.addWidget(self.not_shown)
        body.addStretch()
        self.settings_w = QWidget(objectName="settings")
        self.settings_w.setLayout(body)
        self.scroll = QScrollArea(widgetResizable=True)
        self.scroll.setWidget(self.settings_w)
        for signal in (self.search.textChanged, self.only_changed.toggled, self.only_off_rec.toggled):
            signal.connect(lambda: self.scroll.verticalScrollBar().setValue(0))
        self.empty = QWidget()
        empty = QVBoxLayout(self.empty)
        empty.setContentsMargins(0, 0, 0, 0)
        empty.addWidget(QLabel("Find a model on Hugging Face or use a GGUF file on this computer.", wordWrap=True))
        for title, slot in (("Download models", self.show_discover), ("Import model…", self.add_model)):
            button = QPushButton(title)
            button.clicked.connect(slot)
            empty.addWidget(button)
        empty.addStretch()
        self.save_btn, self.revert_btn = QPushButton("Save", objectName="primary"), QPushButton("Revert")
        self.save_btn.clicked.connect(self.save)
        self.revert_btn.clicked.connect(lambda: self.select_model(self.models.currentRow(), force=True))
        self.presets_btn = QPushButton("Presets")
        menu = QMenu(self.presets_btn)
        menu.addAction("Save these settings as a preset…", self.save_preset)
        menu.addAction("Load a preset…", self.load_preset)
        self.presets_btn.setMenu(menu)
        foot = QHBoxLayout()
        foot.addWidget(self.summary, 1)
        foot.addWidget(self.presets_btn)
        foot.addWidget(self.revert_btn)
        foot.addWidget(self.save_btn)
        panel, panel_lay = pane("panel", settings_head, toggles, self.restart_box, self.empty,
                                self.scroll, rule(), foot)
        panel_lay.setStretchFactor(self.scroll, 1)

        self.split = split = QSplitter(childrenCollapsible=False)
        split.addWidget(centre)
        split.addWidget(panel)
        split.setSizes([480, 690])
        self.discover = Discover(self)
        self.discover.image_models.clicked.connect(self.browse_image_models)
        self.discover.added.connect(self.model_added)
        self.discover.runs_changed.connect(self.update_buttons)
        disc, _ = pane("center", self.discover)
        self.pages = QStackedWidget()
        self.pages.addWidget(split)
        self.pages.addWidget(disc)
        self.benchmarks = benchmarks or Benchmarks(self)
        self.benchmarks.host = self
        self.pages.addWidget(pane("center", self.benchmarks)[0])
        self.pages.addWidget(self.runtime_page())
        self.pages.addWidget(self.create)
        self.pages.addWidget(self.images)
        try:
            from PyQt6.QtWebEngineWidgets import QWebEngineView
        except ImportError:
            pass
        else:
            self.chat_view = QWebEngineView()          # built now, hidden, so Open chat never constructs it mid-click
            self.chat_view.setAcceptDrops(False)
            self.pages.addWidget(self.chat_view)
        self.setup_studio_dialog()
        self.pages.currentChanged.connect(self.page_changed)
        self.pages.currentChanged.connect(self.check_runtime_page)
        self.workspace = workspace = QSplitter(childrenCollapsible=False)
        side.installEventFilter(self)
        side_scroll = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        side_scroll.setWidget(side)
        side_scroll.setMinimumWidth(220)
        workspace.addWidget(side_scroll)
        workspace.addWidget(self.pages)
        workspace.setStretchFactor(1, 1)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(top)
        root.addWidget(workspace, 1)

        for control in self.findChildren((QComboBox, QSpinBox, QSlider)):
            control.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            control.installEventFilter(self)
        for row in (r for sections in self.runtime_sections.values() for sec in sections for r in sec.rows):
            self.describe.toggled.connect(row.info.setChecked)
            if isinstance(row.w, QLineEdit):
                row.w.installEventFilter(self)
        self.other.installEventFilter(self)
        QShortcut(QKeySequence.StandardKey.Save, panel, activated=self.save_btn.click)
        QShortcut(QKeySequence.StandardKey.Find, panel, activated=self.search.setFocus)
        QShortcut(QKeySequence.StandardKey.Find, disc, activated=self.discover.search.setFocus)
        for keys in (QKeySequence.StandardKey.Back, QKeySequence(Qt.Key.Key_Escape)):
            QShortcut(keys, self, activated=lambda: self.pages.setCurrentIndex(0))
        st = QSettings("polystrata", "manager")
        if (geo := st.value("geometry")):
            self.restoreGeometry(geo)
        width = 234 if self.width() < 1180 else 272
        workspace.setSizes([width, self.width() - width])
        for name in ("workspace", "split", "vsplit"):
            if (state := st.value(name)):
                getattr(self, name).restoreState(state)
        self.expand_logs(False)
        self.refresh_models()
        self.timer = QTimer(self, interval=2000, timeout=self.poll)
        self.timer.start()
        self.update_timer = QTimer(self, interval=3600 * 1000, timeout=self.check_updates)
        self.update_timer.start()
        self.check_updates()
        self.poll()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        padding = 8 if self.height() < 700 else 15
        self.header.setContentsMargins(22, padding, 20, padding)
        self.meta_grid.setVerticalSpacing(5 if self.height() < 790 else 9)

    def first_output(self):
        log = self.sender()
        if not log.document().isEmpty():
            log.textChanged.disconnect(self.first_output)
            self.tabs.setCurrentWidget(log)
            self.log_toggle.setChecked(True)

    def expand_logs(self, expanded):
        self.log_toggle.setIcon(icon("down" if expanded else "up"))
        self.log_toggle.setToolTip("Collapse logs" if expanded else "Expand logs")
        self.log_toggle.setAccessibleName(self.log_toggle.toolTip())
        if expanded:
            self.tabs.setMaximumHeight(QWIDGETSIZE_MAX)
            self.tabs.setMinimumHeight(90)
            self.vsplit.restoreState(self.open_log_state)
        else:
            self.open_log_state = self.vsplit.saveState()
            self.tabs.setFixedHeight(self.tabs.tabBar().sizeHint().height() + 1)
            self.vsplit.setSizes([self.vsplit.height(), self.tabs.height()])

    def eventFilter(self, control, event):
        if control is self.sidebar and event.type() == QEvent.Type.Resize:
            self.brand.setFixedWidth(event.size().width() - 12)
        if event.type() == QEvent.Type.FocusOut and (self.only_changed.isChecked() or self.only_off_rec.isChecked()
                                                      or self.search.text()):
            QTimer.singleShot(0, self.refilter)
        if event.type() == QEvent.Type.Wheel and isinstance(control, (QComboBox, QSpinBox, QSlider)):
            event.ignore()  # Scroll the surrounding pane without changing the value.
            return True
        return super().eventFilter(control, event)

    def show_memory(self, gpu):
        vm = psutil.virtual_memory()
        ram_total, avail = vm.total >> 20, vm.available >> 20
        used = ram_total - avail
        self.ram_bar.setValue(1000 * used // ram_total)
        self.ram_val.setText(f"{used / 1024:.1f} / {ram_total / 1024:.0f} GB")
        line = f"RAM free {avail / 1024:.1f} GB"
        mem = gpu_memory(gpu)
        self.vram_bar.setValue(1000 * mem[0] // mem[1] if mem else 0)
        self.vram_val.setText(f"{mem[0] / 1024:.1f} / {mem[1] / 1024:.0f} GB" if mem else "not available")
        if mem:
            line += f"   ·   VRAM {mem[0] / 1024:.1f} / {mem[1] / 1024:.1f} GB"
        self.mem.setText(line)


    # ---- models and settings
    def refresh_models(self):
        """Reloads every config from disk; unsaved edits of the selected model stay on screen, on top of what's there now."""
        keep, edits = self.selected()[0], self.edits()
        self.cfgs = configs() + llamacpp.configs() + strata.configs()
        if self.discover.cat is not None:
            self.discover.load(refresh=True)
        self.notice.hide()
        order = QSettings("polystrata", "manager").value("modelOrder", [], type=list)
        rank = {name: i for i, name in enumerate(order)}
        self.cfgs.sort(key=lambda pc: (rank.get(pc[0].name, len(rank)), label_of(*pc).casefold()))
        files = {}
        for p, c in self.cfgs:
            files.setdefault(model_key(p, c), []).append(p)
        families = {}
        self.cards = {}
        self.models.blockSignals(True)
        self.models.clear()
        for paths in files.values():
            p = keep if keep in paths else paths[0]
            c = self.by_name(p.name)[1]
            family = model_family(c)
            label = label_of(p, c)
            if len(paths) > 1:
                label = SHARD.sub("", Path(model_path(c)).name).removesuffix(".gguf")
            item = QListWidgetItem(label)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
            item.paths, item.family, item.active = paths, family, p
            item.runtimes = {}  # Last configuration selected for each runtime.
            item.runtime_check, item.available = None, []
            for q in paths:
                item.runtimes.setdefault(runtime(self.by_name(q.name)[1]).NAME, q)
            n = len(item.runtimes)
            runtime_label = next(iter(item.runtimes)) if n == 1 else f"{n} runtimes"
            count = f"{len(paths)} configs" if len(paths) > n else ""
            item.setData(ModelList.SUB, " · ".join(filter(None, (runtime_label, model_sub(c, label), count))))
            families.setdefault(family, []).append(item)
            self.cards.update(dict.fromkeys(paths, item))
        self.models.grouped = len(files) > len(families)
        for family, items in families.items():
            if family and self.models.grouped:
                for item in items:
                    short = re.sub("^" + re.escape(family) + "[-_ ]+", "", item.text(), flags=re.I)
                    item.setText(short or item.text())
            self.models.add_family(family, items)
        self.models.blockSignals(False)
        self.cur = self.loaded = None
        self.installed.setText("Local models")
        self.model_info.setVisible(bool(self.cfgs))
        if not self.cfgs:
            self.problem.hide()
            self.restart_box.hide()
        else:
            self.choose_config(keep if keep in self.cards else self.cfgs[0][0])
        if edits and self.selected()[0] == keep:
            rows, other = edits
            for k, v in rows.items():
                self.rows[k].set(v)
            if other is not None:
                self.other.setPlainText(other)
        self.benchmarks.set_models([(p, f"{label_of(p, c)}  ·  {runtime(c).NAME}") for p, c in self.cfgs])
        for w in (self.search, self.only_changed, self.filter_divider, self.describe,
                  self.presets_btn, self.revert_btn, self.save_btn):
            w.setVisible(bool(self.cfgs))
        if not self.cfgs:
            self.settings_title.setText("Add a model")
            self.only_off_rec.hide()
            self.advanced.hide()
        self.empty.setVisible(not self.cfgs)
        self.scroll.setVisible(bool(self.cfgs))
        self.decorate()
        self.on_change()

    def remember_models(self):
        order = []
        for item in self.models.cards():
            order.append(item.active.name)
            order.extend(p.name for p in item.paths if p != item.active)
        QSettings("polystrata", "manager").setValue("modelOrder", order)

    def selected(self):
        return self.by_name(self.cur.name) if self.cur else (None, None)

    def by_name(self, name):
        return next(((p, c) for p, c in self.cfgs if p.name == name), (None, None))

    def current_state(self):
        return {k: r.get() for k, r in self.rows.items()}, self.other.toPlainText().split()

    def dirty(self):
        return self.loaded is not None and self.current_state() != self.loaded

    def edits(self):
        """({setting: value}, other flags' text or None) changed on screen since the model was loaded, or None."""
        if not self.dirty():
            return None
        rows, other = self.current_state()
        return ({k: v for k, v in rows.items() if self.loaded[0][k] != v},
                self.other.toPlainText() if other != self.loaded[1] else None)

    def maintenance_busy(self):
        """Tasks that can't overlap runtime updates or image generation."""
        return (self.launching is not None or self.flushing or self.pictures_run.running()
                or self.draft_run.running() or self.studio_run.running() or self.benchmarks.active()
                or (self.proc is not None and not self.updating_poly)
                or (self.llama_run.running() and not self.checked_server) or self.strata_run.fetching)

    def busy(self, backend=None, *, include_images=True):
        """Model actions only wait for updates to their own runtime."""
        return ((include_images and self.images.active) or self.maintenance_busy()
                or (backend in (None, polystrata) and self.proc is not None)
                or (backend in (None, llamacpp) and self.llama_run.running())
                or (backend in (None, strata) and self.strata_run.running()))

    def downloading(self):
        """A model download or install is running. The rest of Studio stays usable meanwhile."""
        return self.discover.running()

    def select_model(self, row, force=False):
        item = self.models.item(row)
        if item and item.paths:
            self.choose_config(item.active, force)

    def use_runtime(self, backend):
        self.only_off_rec.setVisible(backend is polystrata)
        self.advanced.setVisible(backend is polystrata)
        for r, sections in self.runtime_sections.items():
            for sec in sections:
                sec.setVisible(r is backend)
        self.sections = self.runtime_sections[backend]
        self.rows = {r.s.key: r for sec in self.sections for r in sec.rows}

    def choose_config(self, p, force=False):
        if not force and p != self.cur and self.dirty() and QMessageBox.question(
                self, "PolyStudio", "You have unsaved changes. Discard them?") != QMessageBox.StandardButton.Yes:
            p = self.cur
        item = self.cards[p]
        self.models.blockSignals(True)
        self.models.setCurrentItem(item)
        self.models.blockSignals(False)
        if item.active != p:
            item.active = p
            self.remember_models()
        if p == self.cur and not force:
            self.show_profiles()
            return
        self.cur = p
        p, c = self.selected()
        self.loading = True
        backend = runtime(c)
        self.settings_title.setText(f"{backend.NAME} settings")
        self.use_runtime(backend)
        ctx = context(c)
        self.arch = ctx.get("arch")
        self.show_profiles()
        vals, other = backend.settings(c)
        for key, row in self.rows.items():
            row.apply(ctx)
            row.set(vals.get(key))
        if backend is strata:
            parallel = self.rows["--parallel"]
            fixed = self.arch in QWEN4
            parallel.w.setEnabled(not fixed)
            if fixed:
                parallel.set(None)
                parallel.w.setPlaceholderText("1 · Qwen4 GGUF limit")
        self.other.setPlainText(flag_lines(other))
        self.other.setFixedHeight(min(320, 24 + 17 * max(2, len(flag_lines(other).splitlines()))))
        if backend is not polystrata:
            self.other_caption.setText("Other engine flags")
            self.other_note.setText("Flags not covered above are kept as written.")
        elif poly(c):
            self.other_caption.setText("Other engine flags")
            self.other_note.setText("")
        else:
            self.other_caption.setText("Engine flags")
            self.other_note.setText(f"This model runs on {Path(str(c.get('exe'))).name}, not strata-poly, so its engine "
                                    "flags are edited here as text. The settings above are the server's and apply to it.")
        self.other_note.setVisible(not poly(c))
        self.not_shown.setVisible(poly(c))
        self.show_files(p, c)
        self.show_pictures()
        self.loading = False
        self.loaded = self.current_state()
        self.show_problems()
        self.update_buttons()
        self.on_change()

    def profile_entries(self, paths):
        configs = [self.by_name(p.name)[1] for p in paths]
        labels = [f"{runtime(c).NAME} · {profile_context(c)}" for c in configs]
        return [(p, label if labels.count(label) == 1 else f"{label} · {p.stem.removeprefix('strata-')}")
                for p, label in zip(paths, labels)]

    def show_profiles(self):
        item = self.cards[self.cur]
        self.remove_btn.setToolTip("Remove selected configuration" if len(item.paths) > 1 else "Remove model from list")
        self.remove_btn.setAccessibleName(self.remove_btn.toolTip())
        _, c = self.selected()
        current = runtime(c).NAME
        item.runtimes[current] = self.cur
        single = len(item.runtimes) == 1
        self.runtime_name.setVisible(single)
        self.runtime_name.setText(current)
        names = [name for name in self.runtime_buttons if name in item.runtimes]
        for name, button in self.runtime_buttons.items():
            button.setVisible(not single and name in names)
            if name not in names:
                continue
            edge = "first" if name == names[0] else "last" if name == names[-1] else "middle"
            if button.property("edge") != edge:
                button.setProperty("edge", edge)
                button.style().unpolish(button)
                button.style().polish(button)
            button.setChecked(name == current)
        self.profile.clear()
        profiles = [p for p in item.paths if runtime(self.by_name(p.name)[1]).NAME == current]
        self.profile.setVisible(len(profiles) > 1)
        if len(profiles) > 1:
            for i, (path, label) in enumerate(self.profile_entries(profiles)):
                self.profile.addItem(label, path)
                self.profile.setItemData(i, str(path), Qt.ItemDataRole.ToolTipRole)
            self.profile.setCurrentIndex(profiles.index(self.cur))

        self.show_add_runtime([])
        path = model_path(c)
        if not (path or "").lower().endswith(".gguf") or model_missing(c):
            return
        choices = [name for name in self.import_runtimes(self.arch) if name not in item.runtimes]
        key = path, choices
        if item.runtime_check == key:
            return self.show_add_runtime(item.available)
        item.runtime_check, item.available = key, []

        def done(result):
            if item.runtime_check != key or isinstance(result, Exception):
                return
            item.available = result
            if self.cards.get(self.cur) is item:
                self.show_add_runtime(result)

        if choices:
            self.background.run(lambda: checked_runtimes(path, choices), done)

    def show_add_runtime(self, choices):
        self.other_runtimes = choices
        self.add_runtime.setVisible(bool(choices))
        if choices:
            self.add_runtime.setText(f"Add {choices[0]} settings" if len(choices) == 1 else "Add runtime…")
            self.add_runtime.setToolTip("Create separate settings for the same model files.")

    def strata_available(self, arch):
        return (not arch or arch in strata.GGUF_ARCHS) and strata.compatible(self.strata_report) and bool(strata.executable())

    def import_runtimes(self, arch):
        if not arch:
            return []
        choices = ["llama.cpp"] if llamacpp.executable() else []
        known = (self.discover.cat or {}).get("architectures")
        if is_install(ROOT) and (not known or arch in known):
            choices.append("PolyStrata")
        if self.strata_available(arch):
            choices.append("Strata")
        return choices

    def add_configuration(self):
        if self.other_runtimes and self.confirm_edits():
            self.choose_import(model_path(self.selected()[1]), self.other_runtimes)

    def show_problems(self):
        p, c = self.selected()
        probs = problems(c) if c else []
        self.problem.setVisible(bool(probs))
        if not probs:
            return
        text = f"<b>Can’t start with {runtime(c).NAME}.</b><br>" + "<br>".join(probs)
        lost = bool(model_missing(c))
        if lost:
            text += ("<br><br>Searching this machine for the model files…" if self.scanning else
                     "<br><br>Not found in your home folder or on mounted drives. If it's on a drive that isn't "
                     "connected, connect it; the app looks again on its own.")
        self.problem_text.setText(text)
        self.rescan_btn.setVisible(lost and not self.scanning)
        self.locate_btn.setVisible(lost)

    # ---- finding moved models: a background scan whenever a model's files go missing
    def check_missing(self):
        lost = frozenset(p for p, c in self.cfgs if model_missing(c))
        mounts, self.mounts = self.mounts, str(psutil.disk_partitions(all=True))
        if lost and (lost != self.scanned_for or mounts != self.mounts):  # a drive plugged in counts too
            self.start_scan()
        elif not lost:
            self.scanned_for = None

    def start_scan(self):
        if self.scanning:
            return
        self.scanning, self.scanned_for = True, frozenset(p for p, c in self.cfgs if model_missing(c))
        self.background.run(scan_gguf, self.scan_done)
        self.show_problems()

    def scan_done(self, index):
        self.scanning = False
        index = {} if isinstance(index, Exception) else index
        moved = []
        for p, c in self.cfgs:
            if model_missing(c) and (new := pick(Path(model_path(c)).name, index, self.model_folders())):
                repoint(p, c, new)                  # in place: unsaved edits on screen stay
                moved.append(f"{label_of(p, c)} → {new.parent}")
        self.scanned_for = frozenset(p for p, c in self.cfgs if model_missing(c))
        if moved:
            self.refresh_models()
            self.notice.setText("Found moved model files and updated the settings:<br>" + "<br>".join(moved))
            self.notice.show()
        else:
            self.show_problems()

    def model_folders(self):
        return {Path(model_path(c)).parent for _, c in self.cfgs if model_path(c) and not model_missing(c)}

    def file_dialog_dir(self):
        folders = sorted(self.model_folders())
        return str(folders[0] if folders else Path.home())

    def show_files(self, p, c):
        m = model_path(c)
        self.model_file.setText(Path(m).name if m else "?")
        self.model_file.setToolTip(f"Model file: {m or '?'}\nSettings file: {p}")
        while self.meta_grid.count():
            old = self.meta_grid.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        rows = dict(model_info(m)) if m else {"": "No model file specified."}
        if m and m.lower().endswith(".strata"):
            rows = {"Format": "Strata model pack"}
        if not rows:
            rows[""] = "The model file can't be read."
        if runtime(c) is strata:
            rows["First start"] = strata.preparation_note(c)
        self.model_title.setText(label_of(p, c))
        self.info_scroll.verticalScrollBar().setValue(0)
        if rows.get("Name") == self.model_title.text():
            del rows["Name"]
        for i, (k, v) in enumerate(rows.items()):
            key = QLabel("Embedded name" if k == "Name" else k, objectName="muted")
            val = QLabel(v, wordWrap=True)
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.meta_grid.addWidget(key, i, 0, Qt.AlignmentFlag.AlignTop)
            self.meta_grid.addWidget(val, i, 1)

    def locate(self):
        p, c = self.selected()
        name = Path(model_path(c)).name
        path, _ = QFileDialog.getOpenFileName(self, f"Where is {name}?", self.file_dialog_dir(), f"Model (*{Path(name).suffix})")
        if not path:
            return
        absent = [f.name for f in shards(path) if not f.is_file()]
        if absent:
            QMessageBox.warning(self, "PolyStudio", "That folder doesn't have every file of the model:\n" + "\n".join(absent))
            return
        if Path(path).name != name and QMessageBox.question(
                self, "PolyStudio", f"The file is named differently:\n{Path(path).name}\ninstead of\n{name}\n\nUse it anyway?") \
                != QMessageBox.StandardButton.Yes:
            return
        repoint(p, c, Path(path))
        self.refresh_models()

    def page_changed(self, i):
        current = self.pages.currentWidget()
        images = current is self.images
        create = current is self.create
        self.server_controls.setVisible(not (images or create))
        self.library.setVisible(not (images or create))
        self.images.toolbar.setVisible(images)
        self.images.sidebar.setVisible(images)
        if create:
            self.create.on_shown()
        self.update_buttons()
        self.stop_btn.setText("Stop model" if self.pages.currentWidget() is self.chat_view else "Stop")
        self.back_btn.setVisible(self.pages.currentWidget() is self.chat_view)
        if i < len(self.nav):
            self.nav[i].setChecked(True)
            self.chat_btn.setText("Open chat")
        else:
            for button in self.nav:
                button.setAutoExclusive(False)
                button.setChecked(False)
                button.setAutoExclusive(True)
            self.chat_btn.setText("Open in browser")

    def connect_apps(self):
        if not (self.srv.get("health") or {}).get("model"):
            if self.srv.get("source") or self.launching:
                QMessageBox.information(self, "Connect to apps", "Wait for the server to be ready.")
            elif self.start_btn.isEnabled():
                p, c = self.selected()
                prompt = QMessageBox(self, windowTitle="Connect to apps", textFormat=Qt.TextFormat.PlainText,
                                     text=f"Start {label_of(p, c)} to get its connection settings.")
                start = prompt.addButton("Start model", QMessageBox.ButtonRole.AcceptRole)
                prompt.addButton(QMessageBox.StandardButton.Cancel)
                prompt.exec()
                if prompt.clickedButton() is start and not self.srv.get("source") and self.start_btn.isEnabled():
                    self.start(path=p)
            else:
                QMessageBox.information(self, "Connect to apps", "Select a model you can start in My models first.")
            return
        dialog = Connections(self)
        dialog.exec()
        dialog.setParent(None)

    def open_chat(self, *, browser=False):
        if not self.srv.get("health"):
            return
        if not self.chat:
            try:
                self.chat = Chat(self.srv)
            except OSError as error:
                QMessageBox.warning(self, "PolyStudio", f"Couldn’t open chat.\n{error}")
                return
        url = QUrl(self.chat.url)
        if not browser and not self.chat_view:
            try:
                from PyQt6.QtWebEngineWidgets import QWebEngineView
            except ImportError:  # Linux installs without Qt WebEngine can still chat in a browser.
                browser = True
            else:
                self.chat_view = QWebEngineView()
                self.chat_view.setAcceptDrops(False)
                self.pages.addWidget(self.chat_view)
        if browser:
            if not QDesktopServices.openUrl(url):
                QMessageBox.warning(self, "PolyStudio", "Couldn’t open the default browser.")
        else:
            if self.chat_url != url:      # reuse the view; only reload when the server address changed
                self.chat_view.load(url)
                self.chat_url = url
            self.pages.setCurrentWidget(self.chat_view)
            self.chat_view.setFocus()

    def close_chat(self):
        if self.chat_view and self.pages.currentWidget() is self.chat_view:
            self.pages.setCurrentIndex(0)
        if self.chat:
            self.chat.close()
            self.chat = None

    def open_model_folder(self):
        _, c = self.selected()
        if c and (m := model_path(c)):
            open_in_file_explorer(m)

    def model_menu(self, item, pos):
        """Right-click actions for a model row: start, stop, chat, paths, configuration and removal."""
        p, c = self.selected()
        if not c or self.cards.get(self.cur) is not item:
            return
        paths = item.paths
        menu = QMenu(self)

        def add(text, slot, enabled=True):
            action = menu.addAction(text)
            action.setEnabled(enabled)
            action.triggered.connect(slot)
            return action

        add(self.start_btn.text(), self.start, self.start_btn.isEnabled())
        add("Stop", self.stop, self.stop_btn.isEnabled())
        add("Open chat", self.open_chat, self.chat_btn.isEnabled())
        add("Chat in browser", lambda: self.open_chat(browser=True), self.chat_btn.isEnabled())
        if self.srv.get("health"):
            tab = "#monitor" if self.srv["runtime"] == "Strata" else ""
            add("Open Llama Chat" if self.srv["runtime"] == "llama.cpp" else f"Open {self.srv['runtime']} monitor",
                lambda: QDesktopServices.openUrl(QUrl(f"http://127.0.0.1:{self.srv['port']}/{tab}")))
        menu.addSeparator()
        m = model_path(c)
        if m:
            add("Show in folder", self.open_model_folder)
            add("Copy model path", lambda: QApplication.clipboard().setText(m))
        add("Copy settings path", lambda: QApplication.clipboard().setText(str(p)))
        if model_missing(c):
            add("Find model file…", self.locate)
        if len(paths) > 1:
            sub = menu.addMenu("Configuration")
            for q, label in self.profile_entries(paths):
                action = sub.addAction(label)
                action.setCheckable(True)
                action.setChecked(q == p)
                action.triggered.connect(lambda _=False, q=q: self.choose_config(q))
        menu.addSeparator()
        add("Remove configuration…" if len(paths) > 1 else "Remove from list…", self.remove_model)
        menu.exec(pos)

    def refilter(self):
        text = self.search.text().strip().lower()
        c = self.selected()[1]
        changed = self.only_changed.isChecked()
        off = self.only_off_rec.isChecked() and runtime(c) is polystrata
        for sec in self.sections:
            sec.filter(text, self.advanced.isChecked(), changed, off, poly(c) or runtime(c) is not polystrata)
        flags = self.other.toPlainText().strip().lower()
        extra = not off and (not changed or bool(flags)) and (text in self.other_caption.text().lower() or text in flags)
        extra = runtime(c) is not strata and (extra or self.other.hasFocus())
        self.extra_flags.setVisible(extra)
        empty = bool(self.cfgs) and not extra and not any(sec.isVisibleTo(self.settings_w) for sec in self.sections)
        if empty:
            message = "No setting matches these filters."
            if off:
                message = ("Other filters hide the differences. Clear the search or turn off Changed."
                           if self.off_count else "Your settings match all recommended values for this model.")
            self.no_match.setText(message)
        self.no_match.setVisible(empty)

    def update_recommendations(self):
        if runtime(self.selected()[1]) is not polystrata:
            return
        rows = self.rows

        def suggest(key, override=None, source="Studio"):
            row = rows[key]
            recommendation = (*override, source) if override else row.base_rec
            if (row.t["rec"], row.t["rec_value"], row.source) != recommendation:
                row.show_recommendation(recommendation)

        basin = rows["--basinkv"].get()
        parallel = rows["--batch"].get() not in (None, "0")
        nano = self.arch == "nemochonk"
        suggest("--prompt-batch", ("If a prompt runs out of GPU memory, try a smaller batch.", "") if nano else None)
        suggest("--vram-reserve-mib", ("Leave room for prompt buffers. Keep a working reserve if the default runs out of memory.", "")
                if nano else None)
        if basin:
            suggest("--kv", ("Leave at fp16. BasinKV uses its own GPU and RAM formats.", "default"))
        elif self.arch in INKLING and parallel:
            reset = rows["--kv"].get() in ("q8_0", "q4_0")
            suggest("--kv", ("Parallel Inkling replies need fp16 or supported fp8.", "default" if reset else ""), "PolyStrata")
        else:
            suggest("--kv")
        suggest(INKLING_BELL, ("Leave off for normal use. GPU scheduling is experimental.",
                               "off" if rows[INKLING_BELL].get() == "on" else ""), "PolyStrata")
        blocked = basin or rows["--kv-whole"].get() or rows["--kv-resident"].get() not in (None, "0") or parallel
        blocks = rows["--kv-block-cache"].get() or ""
        length = rows["--max-context"].get() or "8192"
        cache_tip = None
        if blocked:
            cache_tip = ("Leave off with the selected memory or parallel settings.", "default")
        elif blocks.isdecimal() and length.isdecimal():
            # The engine reserves a 4096-token ring and 512 extra four-token blocks.
            limit = 4096 + 4 * (int(blocks) + 512)
            if int(length) <= limit:
                cache_tip = (f"The engine disables this cache at context lengths up to {limit:,} tokens.", "default")
        suggest("--kv-block-cache", cache_tip)
        suggest("--kv-block-stage-above", ("Reset the prompt threshold when the block cache is off.", "default")
                if not blocks else None)
        radix = rows["--radix-prefix"]
        if radix.fits and (radix.get() or radix.t["default"]) == "on" and rows["--prompt-cache"].get() == "0":
            suggest("--prompt-cache", ("Enable checkpoints to reuse branching prompts.", "default"))
        else:
            suggest("--prompt-cache")
        disabled = rows["--no-draft"].get() or rows["--window"].get() == "1" or (
            rows["--batch-mtp"].get() not in (None, "off") and not rows["--batch-mtp-max-seqs"].fits)
        drafter = rows["--draft-model"].get()
        if drafter and disabled:
            suggest("--draft-model", ("The engine ignores this drafter while drafting is disabled.", ""))
        elif self.arch in QWEN4 and drafter and not drafter.lower().endswith(".gguf"):
            suggest("--draft-model", ("If few DFlash2 guesses are accepted, clear this path to try embedded MTP.", ""),
                    "PolyStrata")
        else:
            suggest("--draft-model")
        screen = rows["--draft-screen"].get()
        vocab = rows["--draft-vocab"].get()
        suggest("--draft-vocab-file", ("", "") if disabled or vocab or screen or not rows["--draft-head-q4"].fits else None)
        suggest("--draft-head-q4", ("", "") if disabled else
                ("Off so the engine can use the shortlist.", "default") if screen else None)
        bias = any(r.w.validator().locale().toDouble(r.w.text())[0] > 0
                   for r in (rows["--cache-bias"], rows["--consensus-bias"]))
        suggest("--cache-bias-from-rank", ("Protect the first two experts when applying a bias.", "2") if bias else None,
                "PolyStrata")
        if "--partial-window" in rows:
            partial = rows["--partial-window"].get() not in (None, "0") and not rows["--window"].get()
            suggest("--snap-dtype", ("Use fp16 or bf16 snapshots with a partial cache draft window.", "")
                    if partial else None, "PolyStrata")

    def on_change(self):
        if self.loading or not hasattr(self, "discover"):
            return
        dirty = self.dirty()
        self.nav[0].setText("  My models   ·   Unsaved" if dirty else "  My models")
        if not self.selected()[1]:
            self.summary.setText("")
            self.save_btn.setEnabled(False)
            self.revert_btn.setEnabled(False)
            self.presets_btn.setEnabled(False)
            return
        self.presets_btn.setEnabled(True)
        self.update_recommendations()
        n = sum(r.is_changed() for r in self.rows.values())
        engine = poly(self.selected()[1]) or runtime(self.selected()[1]) is not polystrata
        m = sum(r.off_rec() and (engine or not k.startswith(("--", "env:"))) for k, r in self.rows.items())
        self.off_count = m
        self.only_off_rec.setText(f"Not recommended ({m})")
        summary = "Using defaults" if not n else "1 setting differs from default" if n == 1 else f"{n} settings differ from defaults"
        self.summary.setText("<b>Unsaved changes</b>" if dirty else summary)
        self.save_btn.setEnabled(dirty and not self.busy(runtime(self.selected()[1])))
        self.revert_btn.setEnabled(dirty)
        self.show_restart()
        self.refilter()

    def tune(self):
        self.poll()
        if self.busy() or self.downloading():
            return
        values = {k: row.get() for k, row in self.rows.items()}
        available = {k for k, row in self.rows.items() if row.fits}
        cores = min(psutil.cpu_count(logical=False) or 4, os.cpu_count() or 4)
        plans = []
        for title, edits in tuning.candidates(values, available, cores, self.arch):
            cfg = self.edited_config(edits)
            if not cfg:
                return
            plans.append((title, edits, cfg))
        warning = "Studio will stop and restart the running model using saved settings." if self.srv.get("source") else ""
        dialog = tuning.TuneDialog(self, ROOT, plans, warning)
        if dialog.exec():
            for key, value in plans[dialog.best][1].items():
                self.rows[key].set(value)
            self.summary.setText("Fastest settings selected. Save to keep them.")
        dialog.deleteLater()

    def prepare_tuning(self):
        self.poll()
        srv = self.srv
        if srv.get("source") == "outside":
            QMessageBox.information(self, "Tune", "Stop the external model server before tuning.")
            return False
        if srv.get("source") and (srv.get("answering") or not srv.get("health") or not srv.get("loaded")):
            QMessageBox.information(self, "Tune", "Wait for the running model to finish loading or answering.")
            return False
        self.resume_model = srv.get("loaded")
        if self.resume_model:
            self.stop_service()
            if service()[0] in ("active", "activating", "deactivating"):
                QMessageBox.warning(self, "Tune", "The model server did not stop.")
                return False
        self.timer.stop()
        return True

    def restore_tuning(self):
        self.timer.start()
        self.poll()
        if self.resume_model and not self.srv.get("source"):
            self.start(path=self.resume_model, saved=True)

    def draft_options(self):
        menu = self.draft_menu
        menu.clear()
        p, c = self.selected()
        package = dflash_package(c, self.arch)
        if package:
            repo, rev, files = DFLASH[package]
            folder = data_dir(ROOT) / "drafters" / package
            action = menu.addAction(f"Prepare matching DFlash 2… ({sum(f[1] for f in files) / 1e9:.2f} GB)")

            def prepare():
                self.draft_target = p, folder / files[0][0]
                self.draft_run.fetch(repo, files, folder, ROOT, None, rev, verify_existing=True)
                self.update_buttons()
                self.on_change()

            action.setToolTip(f"{repo} · {files[0][0]}")
            action.triggered.connect(prepare)
        else:
            menu.addAction("No automatic match for this model").setEnabled(False)
        menu.addAction("Choose local drafter…", self.choose_draft)
        menu.addAction("Clear external drafter", lambda: self.set_draft(None))

    def choose_draft(self):
        kind = "DFlash (*.gguf)" if is_llama(self.selected()[1]) else "DFlash 2 (*.safetensors)"
        path, _ = QFileDialog.getOpenFileName(self, "Choose a matching DFlash model", self.file_dialog_dir(), kind)
        if path:
            self.set_draft(Path(path))

    def draft_done(self, code, _config):
        self.update_buttons()
        self.on_change()
        if code:
            return
        p, path = self.draft_target
        self.draft_run.hide()
        if self.cur == p:
            self.set_draft(path)
        else:
            QMessageBox.information(self, "DFlash", f"Downloaded {path}. Return to the original model and choose "
                                    "Prepare again to use the verified file.")

    def set_draft(self, path):
        c = self.selected()[1]
        llama = is_llama(c)
        key = "--spec-draft-model" if llama else "--draft-model"
        if path:
            try:
                if not path.is_file():
                    raise ValueError("The draft file is missing.")
                if llama:
                    method = dflash_method(model_path(c), path)
                    if method not in run_engine_help(c):
                        raise ValueError(f"This llama-server does not advertise {method}. Check Runtimes for an update.")
                    self.rows["--spec-type"].set(method)
                else:
                    if path.suffix != ".safetensors" or not path.stat().st_size:
                        raise ValueError("Choose a DFlash 2 safetensors file for PolyStrata.")
                    if self.arch in QWEN4 and not path.with_name("config.json").is_file():
                        raise ValueError("Qwen4 needs the drafter’s config.json beside its weights.")
                    self.rows["--no-draft"].set(None)
                    if self.rows["--window"].get() == "1":
                        self.rows["--window"].set(None)
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, "DFlash", str(e))
                return
        elif llama:
            self.rows["--spec-type"].set(None)
            self.rows["--spec-draft-n-max"].set(None)
            self.rows["--spec-draft-ngl"].set(None)
        self.rows[key].set(str(path) if path else None)
        self.search.clear()
        self.only_off_rec.setChecked(False)
        self.scroll.ensureWidgetVisible(self.rows[key])
        self.summary.setText("Drafter ready. Tune to compare or Save to keep it." if path else "External drafter cleared.")

    def save(self):
        p, c = self.selected()
        if not c:
            return False
        if runtime(c) is polystrata and self.rows["cfg:host"].get() in ("0.0.0.0", "::") and not self.rows["cfg:api_key"].get() and QMessageBox.question(
                self, "PolyStudio", f"Listen on {self.rows['cfg:host'].get()} without an API key: anyone on your network can "
                "use the model. Save anyway?") != QMessageBox.StandardButton.Yes:
            return False
        config = self.edited_config()
        return bool(config) and self.save_config(p, config)

    def edited_config(self, edits=None):
        c = self.selected()[1]
        values = {k: r.get() for k, r in self.rows.items()}
        values.update(edits or {})
        backend = runtime(c)
        try:
            other = shlex.split(self.other.toPlainText())
            if backend is polystrata:
                return backend.updated(c, values, other, self.loaded[0], self.arch)
            return backend.updated(c, {k: v for k, v in values.items() if v is not None}, other)
        except ValueError as e:
            QMessageBox.warning(self, "PolyStudio", f"Not saved: {e}")

    def save_config(self, p, c):
        if self.srv.get("loaded") == p and c.get("port") != self.srv.get("port") and self.port_busy(c):
            return False
        try:
            write_config(p, c)
        except OSError as e:
            QMessageBox.warning(self, "PolyStudio", f"Not saved: {e}")
            return False
        self.cfgs[self.cfgs.index(self.selected())] = (p, c)
        self.show_profiles()
        self.loaded = self.current_state()
        self.on_change()
        return True

    def preset_folder(self):
        # Keep existing PolyStrata presets discoverable.
        backend = runtime(self.selected()[1])
        return PRESETS if backend is polystrata else backend.profiles_dir() / "presets"

    def save_preset(self):
        """Save settings for other models using the same runtime."""
        folder = self.preset_folder()
        folder.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Save settings as preset", str(folder / "my-settings.json"), "Preset (*.json)")
        if not path:
            return
        path = Path(path).with_suffix(".json")
        c = self.selected()[1]
        preset = {"runtime": runtime(c).NAME.lower(),
                  "settings": {k: v for k, r in self.rows.items() if k not in PRESET_SKIP and (v := r.get()) is not None}}
        if poly(c) and self.other.toPlainText().strip():
            preset["other_flags"] = self.other.toPlainText().strip()
        try:
            path.write_text(json.dumps(preset, indent=1) + "\n")
        except OSError as e:
            QMessageBox.warning(self, "PolyStudio", f"Preset not saved: {e.strerror or e}")
            return
        self.on_change()
        self.summary.setText(self.summary.text() + f"  Saved preset {path}.")

    def load_preset(self):
        """Puts a preset's settings on screen, every other setting back to its default; Save writes them to the model."""
        folder = self.preset_folder()
        folder.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(self, "Load preset", str(folder), "Preset (*.json)")
        if not path:
            return
        try:
            preset = json.loads(Path(path).read_text())
            vals = preset["settings"]
            assert isinstance(vals, dict)
        except (OSError, ValueError, KeyError, TypeError, AssertionError):
            QMessageBox.warning(self, "PolyStudio", f"{Path(path).name} isn't a preset: it has no \"settings\" section.")
            return
        c = self.selected()[1]
        if preset.get("runtime", "polystrata") != runtime(c).NAME.lower():
            QMessageBox.information(self, "PolyStudio", "This preset is for a different runtime. No settings changed.")
            return
        engine = poly(c) or runtime(c) is not polystrata
        if runtime(c) is polystrata:
            try:
                setup, flags, other = parse_args(shlex.split(str(preset.get("other_flags") or "")))
            except ValueError as e:
                QMessageBox.warning(self, "PolyStudio", f"Invalid preset flags: {e}")
                return
            vals = {**flags, **vals}
        skipped = [k for k in vals if k not in self.rows or k in PRESET_SKIP]
        self.loading = True
        for k, r in self.rows.items():
            if k in PRESET_SKIP:
                continue
            v = vals.get(k)
            if v is False and r.s.kind in ("flag", "noflag"):
                v = None                                # flag left out: the default
            elif isinstance(v, bool) and r.s.kind not in ("flag", "noflag"):
                v = "on" if v else "off"
            elif v is not None and not isinstance(v, bool):
                v = str(v).strip()
            numeric_effort = (k == "cfg:reasoning_effort" and self.arch in INKLING and v
                              and re.fullmatch(r"0(?:\.\d+)?", v) and float(v) <= 0.99)
            ok = v is not None and r.fits and r.w.isEnabled() and (engine or not k.startswith(("--", "env:"))) \
                and (r.s.kind not in ("choice", "cbool") or numeric_effort or r.w.findText(v) > 0) \
                and (r.s.kind != "slider" or v.isdigit())
            r.set(v if ok else None)
            if ok:              # a number field holding text, a switch given a word, a slider below its range
                ok = str(r.slider.value()) == v if r.s.kind == "slider" else \
                    r.get() == v and (not isinstance(r.w, QLineEdit) or r.w.hasAcceptableInput())
                if not ok:
                    r.set(None)
            if v is not None and not ok:
                skipped.append(k)
        if poly(c):
            self.other.setPlainText(flag_lines(setup + other))
        self.loading = False
        self.on_change()
        self.summary.setText(self.summary.text() + f"  Loaded {Path(path).name}.")
        if skipped:
            QMessageBox.information(self, "PolyStudio", "Loaded. Left at the default, because this model doesn't have "
                                    "them or the preset's value doesn't fit:\n"
                                    + "\n".join(EVERY[k].label if k in EVERY else k for k in skipped))

    def needs_restart(self):
        """None, "unsaved" or "saved": edits on screen, or saved since it started, that the running model doesn't use.
        The server reads its config once, at start."""
        p, c = self.selected()
        if not c or p != self.srv.get("loaded"):
            return None
        if self.dirty():
            return "unsaved"
        try:
            return "saved" if self.srv.get("since") and p.stat().st_mtime > self.srv["since"] else None
        except OSError:
            return None

    def show_restart(self):
        why = self.needs_restart()
        self.restart_box.setVisible(bool(why))
        if not why:
            return
        self.restart_text.setText("This model is running. Your changes take effect when it restarts." if why == "unsaved"
                                  else "Saved. The running model still uses the settings it started with.")
        self.restart_btn.setText("Save and restart" if why == "unsaved" else "Restart now")
        c = self.selected()[1]
        self.restart_btn.setEnabled(not self.busy(runtime(c)) and not problems(c))

    def restart(self):
        if self.dirty() and not self.save():
            return
        self.start()

    # ---- reading pictures
    def show_pictures(self):
        p, c = self.selected()
        if runtime(c) is not polystrata:
            self.pictures_box.hide()
            return
        t = vision_tables(TERM)
        fam = vision_family(c, t) if c else None
        self.pictures_box.setVisible(bool(fam))
        if not fam or self.pictures_run.running():
            return
        d, v, off = t["families"][fam], c.get("vision"), c.get("vision_off")
        self.pictures.setChecked(bool(v))
        if v:
            note = f"Send pictures via Open chat or the API. The {'GPU' if v.get('gpu') else 'CPU'} processes them."
        elif off and Path(off.get("exe", "")).is_file() and Path(off.get("mmproj", "")).is_file():
            note = "Off. Turning it on takes effect at the model's next start."
        elif steps := self.pictures_steps(d, c):
            note = (f"Off. Turning it on {steps}. That happens once: after it, turning pictures on is instant for "
                    "every model of this kind.")
        else:
            note = "Off."
        self.pictures_note.setText(note)

    def pictures_steps(self, d, c):
        return " and ".join(([f"downloads the picture encoder ({d['size'] / 1e9:.1f} GB)"]
                             if not find_encoder(d, self.cfgs) else [])
                            + (["compiles the picture reader (a few minutes)"] if not vision_exe(c).is_file() else []))

    def toggle_pictures(self, on):
        p, c = self.selected()
        t = vision_tables(TERM)
        fam = vision_family(c, t) if c else None
        if not fam:
            return
        if not on:
            c["vision_off"] = c.pop("vision")
            return self.pictures_written(p, c)
        off = c.get("vision_off")
        if off and Path(off.get("exe", "")).is_file() and Path(off.get("mmproj", "")).is_file():
            c["vision"] = c.pop("vision_off")
            return self.pictures_written(p, c)
        d = t["families"][fam]
        encoder, build = find_encoder(d, self.cfgs), not vision_exe(c).is_file()
        if encoder and not build:                       # another model of this family fetched the files
            c.pop("vision_off", None)
            c["vision"] = vision_section(c, encoder, t)
            return self.pictures_written(p, c)
        question = f"Turn on pictures for {label_of(p, c)}? This {self.pictures_steps(d, c)}."
        # a compile replaces engine files, so it stops the running model; a download alone doesn't need to
        if not (self.before_setup(question, after_download=not encoder) if build else
                QMessageBox.question(self, "PolyStudio", question) == QMessageBox.StandardButton.Yes):
            self.pictures.setChecked(False)
            return
        encoder = encoder or Path(model_path(c)).with_name(d["mmproj"])
        c.pop("vision_off", None)
        c["vision"] = vision_section(c, encoder, t)
        write_config(p, c)
        self.pictures_undo = p
        self.pictures_note.setText("")
        self.pictures_run.fetch(d["repo"], [] if encoder.is_file() else [(d["mmproj"], d["size"], d["sha"])],
                                encoder.parent, ROOT, ["--update"] if build else None, rev=d["rev"],
                                # setup's update without its git pull: it compiles the reader a "vision" entry asks for
                                env={"STRATA_UPDATE_PULLED": "1"}, before=self.stop_polystrata if build else None)
        self.update_buttons()

    def pictures_written(self, p, c):
        write_config(p, c)
        self.show_pictures()
        self.show_restart()

    def pictures_done(self, code, _config):
        """Takes the "vision" entry back out when the download or compile didn't give the files it names."""
        q, self.pictures_undo = self.pictures_undo, None
        k = json.loads(q.read_text())
        v = k.get("vision") or {}
        broken = code or not (Path(v.get("exe", "")).is_file() and Path(v.get("mmproj", "")).is_file())
        if broken:
            k.pop("vision", None)
            write_config(q, k)
        if broken and not code:
            QMessageBox.warning(self, "PolyStudio", "Setup finished but didn't make the picture reader, so pictures "
                                "stay off. See Activity for details.")
        if not broken:
            self.pictures_run.hide()
        self.refresh_models()
        self.update_buttons()

    # ---- server
    def benchmark_details(self, path):
        _, c = self.by_name(path.name)
        if not c:
            return 0, "Check My models."
        if issues := problems(c):
            return 0, issues[0]
        return context_limit(c), ""

    def start(self, *, path=None, saved=False):
        p, c = self.by_name(path.name) if path else self.selected()
        if self.busy(runtime(c)):
            return False
        if self.images.engine.process:
            self.images.release()
        if not c or problems(c) or self.launching:
            return
        if not saved and p == self.selected()[0] and self.dirty():
            b = QMessageBox.question(self, "PolyStudio", "Save your changes before starting?",
                                     QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                                     | QMessageBox.StandardButton.Cancel)
            if b == QMessageBox.StandardButton.Cancel:
                return
            if b == QMessageBox.StandardButton.Save:
                if not self.save():
                    return
                p, c = self.selected()
        if runtime(c) is strata:
            if self.discover.installing_strata():
                QMessageBox.information(self, "Strata", "Wait for Strata setup to finish before starting the server.")
                return False
            self.launching = strata.Launch()
            self.update_buttons()
            self.server_log.setPlainText("Checking the model and downloads with Strata Terminal…")
            self.tabs.setCurrentWidget(self.server_log)
            self.log_toggle.setChecked(True)
            self.background.run(lambda: strata.plan(c, self.launching), lambda plan: self.strata_plan(p, c, plan))
            return True
        if not self.prepare_start(p, c):
            return
        llama = is_llama(c)
        workdir = p.parent if llama else TERM
        if llama:
            server = llamacpp.command(c)
            if "--metrics" not in server:
                server.append("--metrics")
            if SYSTEMD:
                server.extend(["--log-file", str(p.with_suffix(".log"))])
            description = f"PolyStudio llama.cpp {p.name}"
        else:
            server = polystrata.command(ROOT, p, c.get("port", 8080))
            description = f"PolyStrata {p.name}"
        if SYSTEMD:
            # a user service: outlives this window, and a low-memory kill hits only it. No --collect: a failed start
            # stays visible as "failed" until the next start or stop
            r = subprocess.run(["systemd-run", "--user", "--unit", UNIT, "--description", description,
                                "-p", f"WorkingDirectory={workdir}", *server], capture_output=True, text=True)
            if r.returncode:
                QMessageBox.warning(self, "PolyStudio", f"Could not start:\n{r.stderr}")
                return
        else:       # Windows: CREATE_NO_WINDOW gives it a hidden console of its own, which Stop sends Ctrl+C to
            with open(p.with_suffix(".log") if llama else server_out(), "wb") as out:
                proc = subprocess.Popen(server, cwd=workdir, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                        **({"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else
                                           {"start_new_session": True}))
            remember({"pid": proc.pid, "created": psutil.Process(proc.pid).create_time(), "config": p.name,
                      "at": time.time()})
        self.started_at = time.monotonic()
        self.server_log.clear()
        self.tabs.setCurrentWidget(self.server_log)
        self.log_toggle.setChecked(True)
        self.poll()
        usage.start(self.srv)
        return True

    def port_busy(self, c):
        port = c.get("port", 8080)
        if not isinstance(port, int) or not 1 <= port <= 65535:
            QMessageBox.warning(self, "PolyStudio", "Choose a port from 1 to 65535 under Server.")
            return True
        if not port_in_use(port):
            return False
        QMessageBox.warning(self, "PolyStudio", f"Port {port} is unavailable. Choose a different port under Server.")
        return True

    def prepare_start(self, p, c):
        same_port = self.srv.get("source") and self.srv.get("port") == c.get("port", 8080)
        if not same_port and self.port_busy(c):
            return False
        if self.srv.get("source") == "outside":
            if QMessageBox.question(self, "PolyStudio", f"{self.srv['label']} was started outside this app. "
                                    f"Stop it and start {label_of(p, c)}?") != QMessageBox.StandardButton.Yes:
                return
            self.stop_pid(self.srv["pid"])
        elif self.stop_service() is False:
            return False
        return not same_port or not self.port_busy(c)

    def strata_plan(self, p, c, plan):
        if self.launching.cancelled:
            return self.strata_done(p, None)
        if isinstance(plan, Exception):
            self.strata_done(p, plan)
            return
        if plan and QMessageBox.question(self, "Start with Strata",
                                         f"{plan}\n\nStart {label_of(p, c)}?") != QMessageBox.StandardButton.Yes:
            self.strata_done(p, None)
            return
        if not self.prepare_start(p, c):
            self.strata_done(p, None)
            return
        self.server_log.setPlainText("Strata is preparing the model and starting the server…")
        self.background.run(lambda: strata.start(c, self.launching), lambda result: self.strata_done(p, result))

    def cancel_strata(self):
        self.launching.cancelled = True
        self.cancel_launch.setEnabled(False)
        self.status.setText("Cancelling Strata…")

    def strata_done(self, p, result):
        cancelled = self.launching.cancelled
        self.launching = None
        if cancelled:
            # Once the engine starts, wait for its instance ID so Stop cannot affect another server.
            if p and result and not isinstance(result, Exception):
                remember(dict(result, config=p.name))
                self.stop_service()
            self.server_log.setPlainText("Cancelled.")
        elif isinstance(result, Exception):
            self.server_log.setPlainText(str(result))
            QMessageBox.warning(self, "Could not start Strata" if p else "Could not add model", str(result))
        elif not p:
            self.model_added(result)
            self.pages.setCurrentIndex(0)
        elif result:
            remember(dict(result, config=p.name))
            self.server_log.setPlainText("Strata started.")
        else:
            self.server_log.setPlainText("Strata launch cancelled.")
        self.poll()
        if p and result and not cancelled and not isinstance(result, Exception):
            usage.start(self.srv)
        if self.close_after_cancel:
            self.close_after_cancel = False
            self.close()

    def stop(self, *_):
        if self.srv.get("source") == "outside":
            if QMessageBox.question(self, "PolyStudio", f"{self.srv['label']} was started outside this app. Stop it?") \
                    != QMessageBox.StandardButton.Yes:
                return
            self.stop_pid(self.srv["pid"])
        else:
            self.stop_service()
        self.poll()

    def stop_service(self):
        self.close_chat()
        usage.checkpoint(self.srv)
        rec = started()
        if rec.get("instance"):
            if alive(rec):
                stopped = []
                self.background.run(lambda: strata.stop(rec), stopped.append)
                self.wait_for(lambda: bool(stopped), 125)
                if not stopped or isinstance(stopped[0], Exception):
                    QMessageBox.warning(self, "Could not stop Strata", str(stopped[0]) if stopped else "Stop timed out.")
                    return False
            remember({})
            return
        if SYSTEMD:
            if service()[0] in ("inactive", "failed"):
                subprocess.run(["systemctl", "--user", "reset-failed", UNIT], capture_output=True)
                return
            stop = subprocess.Popen(["systemctl", "--user", "stop", UNIT], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.wait_for(lambda: stop.poll() is not None, 120)
            subprocess.run(["systemctl", "--user", "reset-failed", UNIT], capture_output=True)
            return
        if alive(rec):
            self.stop_pid(rec["pid"])
        remember({})

    def stop_pid(self, pid):
        """Stops a server by its Ctrl+C path (SIGTERM; Ctrl+C on Windows), which ends its engine too. What still runs
        after 30 s is killed, with everything it started."""
        self.close_chat()
        try:
            proc = psutil.Process(pid)
            tree = [proc]
            tree += proc.children(recursive=True)
            interrupt(pid) if WINDOWS else proc.terminate()
            wait = 30
        except psutil.NoSuchProcess:
            return
        except (OSError, subprocess.SubprocessError, psutil.Error):
            wait = 0
        def exited():
            try:
                return not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return True
        self.wait_for(exited, wait)
        for q in tree:
            try:
                q.kill()
            except psutil.Error:
                pass

    def wait_for(self, done, secs):
        """Waits up to secs for done() with the window drawn but not clickable, so nothing starts mid-stop."""
        self.status.setText("<b>Stopping…</b>")
        self.timer.stop()
        self.setEnabled(False)
        end = time.monotonic() + secs
        while not done() and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.05)
        self.setEnabled(True)
        self.timer.start()

    def flush_cache(self):
        port, key, label = self.srv["port"], self.srv["key"], self.srv["label"]
        self.flushing = True
        self.update_buttons()

        def done(result):
            self.flushing = False
            self.update_buttons()
            status = result.get("status") if isinstance(result, dict) else None
            if status in ("ok", "partial") and "flushed" in result and "skipped" in result:
                saved, skipped = result["flushed"], result["skipped"]
                message = f"Saved {saved} chat{'s' if saved != 1 else ''}. Skipped {skipped}."
                if result.get("timed_out") or status == "partial":
                    message += " The save was incomplete. Try again when the model is idle."
                elif not saved and not skipped:
                    message = ("No chats saved. Check the cache folders and minimum chat length under "
                               "Reusing earlier prompts. Restart after changing settings.")
            elif status == "busy":
                message = "The model is busy. Try again after the reply finishes."
            elif status in ("unsupported", "not_loaded"):
                message = "The running model can’t save its cache. Check that the engine is updated and loaded."
            else:
                message = f"Couldn’t confirm the cache save. {result if isinstance(result, Exception) else ''}"
            QMessageBox.information(self, f"Chat cache · {label}", message)

        self.background.run(lambda: get_json(port, "/v1/cache/flush", key, post=True), done)

    def poll(self):
        state, name, when, app_pid = service()
        source, pid = ("app" if state in ("active", "activating") else None), None
        if not source and state != "failed" and (o := outside_server()):
            (pid, name), source = o, "outside"
        if source == "app":
            pid = app_pid
        started_at = since(pid)
        started_p, started_c = self.by_name(name)
        port = started_c.get("port", 8080) if started_c else None
        key = started_c.get("api_key") if started_c else None
        llama = is_llama(started_c)
        detached = started() if runtime(started_c) is strata else {}
        if detached:
            port = detached["port"]
        if app_pid and not detached:
            # Port changes take effect after restart, even if Studio was closed after saving.
            try:
                cmd = psutil.Process(app_pid).cmdline()
                port = int(cmd[cmd.index("--port") + 1])
            except (psutil.Error, ValueError, IndexError):
                pass
        health = get_json(port, "/health", key) if source and port else None
        if llama and health:
            if health.get("status") != "ok":
                health = None
            elif started_at and started_at == self.srv.get("since") and self.srv.get("health"):
                health = self.srv["health"]
            else:
                health = llamacpp.health(get_json(port, "/props"), started_c)
        loaded_p, loaded_c = started_p, started_c
        if health and runtime(started_c) is polystrata and (not started_c or started_c.get("model_name") != health.get("model")):
            loaded_p, loaded_c = next(((q, d) for q, d in self.cfgs if runtime(d) is polystrata
                                       and d.get("model_name") == health.get("model")),
                                      (started_p, started_c))
        label = label_of(loaded_p, loaded_c) if loaded_c else (health or {}).get("model") or name or "?"
        # Only /metrics reports engine capabilities. Read it once per model load.
        running = (started_at, port, health.get("model")) if health and health.get("loaded") else None
        can_flush = self.srv.get("can_flush") if running and running == self.srv.get("running") else None
        version = self.srv.get("version") if running and running == self.srv.get("running") else None
        if running and version is None:
            props = health if llama else get_json(port, "/props", key) or {}
            version = str(props.get("build_info") or health.get("version") or "").removeprefix(runtime(started_c).NAME + " ")
        if running and not llama and can_flush is None:
            metrics = get_json(port, "/metrics", key)
            if metrics:
                can_flush = (metrics.get("engine") or {}).get("cache_flush") == 1
        self.srv = {"source": source, "pid": pid, "port": port, "health": health, "loaded": loaded_p if source else None,
                    "key": key, "running": running, "can_flush": can_flush,
                    "label": label, "state": state, "since": started_at, "version": version,
                    "runtime": runtime(started_c).NAME}
        if self.chat and not self.chat.matches(self.srv):
            self.close_chat()
        dialog = self.findChild(Connections)
        if dialog and (not source or started_at != dialog.server["since"] or port != dialog.port
                       or (health and health.get("model") != dialog.model)):
            dialog.reject()

        chip = ("FAILED", "failed") if state == "failed" else ("STOPPED", "") if not source else \
            ("LOADING", "loading") if not health else ("RUNNING", "ready")
        if state == "failed":
            at = f" at {when[0]}" if when else ""
            self.status.setText(f"<b>No model running.</b> The last start{at} failed or crashed: {label}. "
                                "The server log shows why.")
            if runtime(started_c) is strata:
                out = "The Strata server exited. Check Strata Terminal for details."
            elif SYSTEMD:
                out = subprocess.run(["journalctl", "--user", "-u", UNIT, "-n", "40", "--no-pager", "-o", "cat"],
                                     capture_output=True, text=True).stdout
            else:
                try:
                    log = started_p.with_suffix(".log") if llama else server_out()
                    out = "\n".join(log.read_text(errors="replace").splitlines()[-40:])
                except OSError:
                    out = ""
            if out != self.server_log.toPlainText():
                self.server_log.setPlainText(out)
                self.server_log.verticalScrollBar().setValue(self.server_log.verticalScrollBar().maximum())
        elif not source:
            self.status.setText("Server stopped")
        else:
            where = "  ·  started outside this app" if source == "outside" else ""
            if started_c and started_c.get("host") in ("0.0.0.0", "::") and (ip := lan_address()):
                where += f"<br>Network: http://{ip}:{port}/v1"
            if not health:
                secs = f" {time.monotonic() - self.started_at:.0f} s" if self.started_at and source == "app" else ""
                line = f"<b>Loading:</b> {label}…{secs}"
            elif not health.get("loaded"):
                line = f"<b>Idle:</b> {label}<br>The model will reload on the next request."
            elif llama:
                busy = any(slot.get("is_processing") for slot in get_json(port, "/slots") or [])
                self.srv["answering"] = busy
                if busy:
                    chip = ("ANSWERING", "busy")
                    doing = "answering"
                else:
                    doing = "idle"
                line = f"<b>Ready:</b> {label}  ·  {doing}"
            else:
                st = get_json(port, "/status", key) or {}
                self.srv["answering"] = bool(st.get("busy") or st.get("queued"))
                if st.get("busy"):
                    chip = ("ANSWERING", "busy")
                    tps = f", {st['tokens_per_s']} tok/s" if st.get("tokens_per_s") else ""
                    doing = f"answering ({st.get('elapsed_s', 0):.0f} s{tps})"
                    if st.get("queued"):
                        doing += f", {st['queued']} waiting"
                else:
                    doing = "idle"
                line = f"<b>Ready:</b> {label}  ·  {doing}"
            self.status.setText(f"{line}  ·  {self.srv['runtime']}<br>API: http://127.0.0.1:{port}/v1{where}")
            if health:
                self.started_at = None
        if self.launching:
            launch = self.launching
            secs = time.monotonic() - launch.started
            stage = launch.stage
            if launch.cancelled:
                stage = "Stopping Strata as soon as it finishes loading" if stage == "Loading model" else "Cancelling Strata"
            self.status.setText(f"{stage}… {secs:.0f} s")
            chip = ("LOADING", "loading")
            if launch.log:
                self.show_log(launch.log, time.time() - secs)
        if self.chip.toolTip() != chip[0]:
            self.chip.setToolTip(chip[0])
            self.chip.setAccessibleDescription(chip[0])
            self.chip.setProperty("state", chip[1])
            self.chip.style().unpolish(self.chip)
            self.chip.style().polish(self.chip)
        if source and loaded_c and not self.launching:
            log = loaded_p.with_suffix(".log") if llama else loaded_c.get("log")
            self.show_log(strata.log_path(detached["profile"]) if detached else log)
        self.show_memory(int((loaded_c or self.selected()[1] or {}).get("gpu") or 0))
        self.check_missing()
        self.decorate()
        self.update_buttons()

    def decorate(self):
        """Chips on the list's rows: the loaded model's state, and models that can't start."""
        for it in self.models.cards():
            p, c = self.by_name(it.active.name)
            chips, tip = [], f"{label_of(p, c)}\n{model_path(c) or p}\nDrag to reorder models and families."
            if self.srv.get("loaded") in it.paths:
                h = self.srv.get("health")
                chips = [("Loaded", GREEN) if h and h.get("loaded") else ("Unloaded", GREY) if h else ("Loading", AMBER)]
            elif problems(c):
                chips, tip = [("Files missing" if model_missing(c) else "Setup needed", RED)], "\n".join(problems(c))
            if it.data(ModelList.CHIPS) != chips:
                it.setData(ModelList.CHIPS, chips)
            if it.toolTip() != tip:
                it.setToolTip(tip)

    def update_buttons(self):
        p, c = self.selected()
        busy = self.busy()
        model_busy = self.busy(runtime(c))
        installing = busy or self.downloading()            # updates and switches wait for installs too
        src, loaded = self.srv.get("source"), self.srv.get("loaded")
        if not self.srv.get("running") or not loaded or not p:
            action = "Start"
        elif p == loaded:
            action = "Restart"
        elif loaded in self.cards[p].paths:
            action = "Switch runtime" if runtime(c) is not runtime(self.by_name(loaded.name)[1]) else "Switch configuration"
        else:
            action = "Switch model"
        self.start_btn.setText(action)
        issues = problems(c) if c else []
        show_stop = bool(src) and (self.pages.currentIndex() != 0 or p == loaded or not loaded or not c or bool(issues))
        self.start_btn.setVisible(not show_stop and not self.launching)
        self.stop_btn.setVisible(show_stop and not self.launching)
        self.cancel_launch.setVisible(bool(self.launching))
        self.cancel_launch.setEnabled(bool(self.launching and not self.launching.cancelled))
        self.start_btn.setEnabled(bool(c) and not issues and not model_busy)
        self.start_btn.setToolTip("\n".join(issues))
        self.stop_btn.setEnabled(bool(src) and not self.busy(runtime(self.srv)))
        self.chat_btn.setEnabled(bool(self.srv.get("health")))
        self.flush_btn.setVisible(bool(self.srv.get("can_flush")))
        self.flush_btn.setEnabled(not self.busy(runtime(self.srv)))
        self.flush_btn.setText("Saving chat cache…" if self.flushing else "Save chat cache to disk")
        self.discover.reuse.setEnabled(not busy)
        self.add_runtime.setEnabled(not installing)
        self.tune_btn.setVisible(bool(c and (is_llama(c) or poly(c))))
        self.tune_btn.setEnabled(bool(c) and not issues and not installing)
        self.draft_btn.setVisible(bool(c and (is_llama(c) or (poly(c) and self.rows["--draft-model"].fits))))
        self.draft_btn.setEnabled(not installing)
        self.update_btn.setEnabled(not installing and not self.checking)
        show_update = self.has_studio_update and not self.studio_run.running() and not self.checking
        self.changes.setVisible(show_update)
        self.update_btn.setVisible(show_update)
        self.app_check_btn.setEnabled(not self.proc and not self.checking and not self.studio_run.running())
        checking_blocked = self.busy(include_images=False)
        self.check_btn.setEnabled(not checking_blocked and not self.runtime_checks)
        limited = self.llama_retry_at > time.time()
        self.llama_row.retry.setEnabled(not checking_blocked and not limited)
        self.llama_row.retry.setText(time.strftime("Retry at %H:%M:%S", time.localtime(self.llama_retry_at))
                                 if limited else "Retry check")
        self.poly_row.retry.setEnabled(not checking_blocked)
        self.strata_row.retry.setEnabled(not checking_blocked)
        self.channel.setEnabled(not busy and not self.checking)
        ready = not self.maintenance_busy() and not self.downloading()
        can_install = not installing and not src
        pending = self.pending_runtime_updates()
        self.update_all_btn.setVisible(len(pending) > 1 and not self.runtime_checks)
        self.update_all_btn.setEnabled(ready and not src and len(pending) > 1 and not self.runtime_checks)
        self.poly_update.setEnabled("poly" not in self.runtime_checks and
                                    (ready and not self.proc if self.poly_installed else can_install))
        self.llama_update.setEnabled("llama" not in self.runtime_checks and
                                     (ready and not src if "llama" in pending else can_install))
        self.llama_target.setEnabled(self.llama_update.isEnabled())
        self.strata_update.setEnabled("strata" not in self.runtime_checks and
                                      (ready and not src if "strata" in pending else can_install))
        for button in (self.choose_server, self.poly_folder, self.poly_install):
            button.setEnabled(can_install)
        self.choose_strata_action.setEnabled(can_install and "strata" not in self.runtime_checks)
        reason = ("Wait for llama.cpp to finish installing." if self.llama_run.running() and not self.checked_server else
                  "Wait for Strata to finish installing." if self.strata_run.fetching else
                  "Wait for the PolyStudio update to finish." if self.studio_run.running() else
                  "Wait for downloads to finish before installing or updating." if self.downloading() else
                  "Wait for the current task to finish before installing or updating." if not ready else
                  "Stop the server to change installations or update llama.cpp or Strata." if src else "")
        self.runtime_note.setText(reason)
        self.runtime_note.setVisible(bool(reason))
        self.remove_btn.setEnabled(bool(c) and not model_busy)
        m = model_path(c) if c else None
        mp = Path(m) if m else None
        can_open = bool(mp and (mp.exists() or mp.parent.is_dir()))
        self.open_folder_btn.setEnabled(can_open)
        self.open_folder_btn.setToolTip(
            f"Show {mp} in file explorer" if mp and mp.exists() else
            f"Open {mp.parent} in file explorer" if can_open else
            f"Model folder not found: {mp.parent}" if mp else ""
        )
        self.pictures.setEnabled(not installing)
        self.save_btn.setEnabled(self.dirty() and not model_busy)
        self.save_btn.setToolTip("Saving waits until the download or update is done" if model_busy else "")
        self.show_restart()
        self.benchmarks.refresh()

    def show_log(self, path, since=0):
        try:
            with open(path, "rb") as f:
                stat = os.fstat(f.fileno())
                if stat.st_mtime < since:
                    return
                f.seek(max(0, stat.st_size - 12000))
                text = f.read().decode(errors="replace")
        except (OSError, TypeError):
            return
        if text != self.server_log.toPlainText():
            self.server_log.setPlainText(text)
            self.server_log.verticalScrollBar().setValue(self.server_log.verticalScrollBar().maximum())

    # ---- maintenance (setup.sh and git, output streamed to the setup tab)
    def run(self, program, args, title, refresh=True, then=None):
        if self.proc:
            return
        if not self.strata_run.running():
            self.setup_log.clear()
        self.setup_log.appendPlainText(f"$ {program} {' '.join(args)}\n")
        self.log_toggle.setChecked(True)
        self.tabs.setCurrentWidget(self.setup_log)
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.append_output)
        self.proc.finished.connect(lambda code, _s: self.done(title, code, refresh, then))

        def failed(error):
            if error == QProcess.ProcessError.FailedToStart:
                self.setup_log.appendPlainText(self.proc.errorString())
                self.done(title, -1, refresh, then)

        self.proc.errorOccurred.connect(failed)
        if program == "setup":
            start_setup(self.proc, ROOT, *args)
        else:
            self.proc.setWorkingDirectory(str(STUDIO))
            self.proc.start(program, args)
            self.proc.closeWriteChannel()
        self.update_buttons()

    def append_output(self):
        output = bytes(self.proc.readAllStandardOutput()).decode(errors="replace").replace("\r", "\n")
        if self.updating_poly:
            # Other jobs can write to Activity between chunks from setup.
            marker = "strata-poly was NOT updated"
            tail = self.poly_tail + output
            self.poly_retry |= marker in tail
            self.poly_tail = tail[-len(marker):]
        self.setup_log.moveCursor(QTextCursor.MoveOperation.End)
        self.setup_log.insertPlainText(output)
        self.setup_log.moveCursor(QTextCursor.MoveOperation.End)

    def done(self, title, code, refresh, then=None):
        self.setup_log.appendPlainText(f"\n{title}: {'done' if code == 0 else f'failed (exit {code})'}")
        self.proc = None
        if then:
            then(code)
        if refresh:
            self.refresh_models()
        self.update_buttons()

    def before_setup(self, question=None, after_download=False):
        """Asks (always when there's a question) and stops the running model: setup may replace its engine files.
        Other runtimes use separate files and can stay up."""
        if self.updating_poly:
            QMessageBox.information(self, "PolyStrata", "Wait for the PolyStrata update to finish.")
            return False
        if self.benchmarks.active():
            QMessageBox.information(self, "Benchmarks", "Wait for the benchmark to finish or cancel it first.")
            return False
        warn = [f"This stops {self.srv['label']} {'when the download is done' if after_download else 'first'}."] \
            if self.srv.get("source") and runtime(self.srv) is polystrata else []
        if (question or warn) and QMessageBox.question(self, "PolyStudio", " ".join([question or "Continue?", *warn])) \
                != QMessageBox.StandardButton.Yes:
            return False
        if not after_download:
            self.stop_polystrata()
        return True

    def stop_polystrata(self):
        if runtime(self.srv) is polystrata:
            self.stop_server()

    def stop_server(self):
        if self.srv.get("source") == "outside":
            self.stop_pid(self.srv["pid"])
        elif self.srv.get("source"):
            return self.stop_service()

    def setup(self, args, title):
        if self.before_setup():
            self.run("setup", args, title)

    def engine_help(self):
        p, c = self.selected()
        if not c:
            return
        text = run_engine_help(c)
        self.setup_log.setPlainText(f"$ {c.get('exe')} --help\n{text}")
        self.log_toggle.setChecked(True)
        self.tabs.setCurrentWidget(self.setup_log)

    # ---- Runtime installations and updates
    def root(self):
        return ROOT

    def runtime_page(self):
        self.runtime_checks = set()
        self.updating_poly = False
        self.runtime_checked = None
        self.llama_retry_at = 0
        header = QHBoxLayout()
        header.addWidget(QLabel("Runtimes", objectName="title"), 1)
        self.check_btn = QPushButton(icon("refresh"), " Check for updates")
        self.check_btn.clicked.connect(self.check_runtimes)
        header.addWidget(self.check_btn)
        self.update_all_btn = QPushButton("Update all…", objectName="primary")
        self.update_all_btn.clicked.connect(lambda: self.update_runtimes(self.pending_runtime_updates()))
        header.addWidget(self.update_all_btn)
        page, layout = pane("center", header)
        layout.setContentsMargins(30, 26, 30, 26)
        self.runtime_note = QLabel(wordWrap=True, objectName="badge")
        layout.addWidget(self.runtime_note)
        self.runtime_groups = {}
        for title in ("Updates", "Installed", "More runtimes"):
            group = QWidget()
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(0, 16, 0, 0)
            group_layout.setSpacing(12)
            group_layout.addWidget(QLabel(title, objectName="runtimeHeading"))
            panel = QFrame(objectName="runtimeGroup")
            group_layout.addWidget(panel)
            rows = QVBoxLayout(panel)
            rows.setContentsMargins(0, 0, 0, 0)
            rows.setSpacing(0)
            self.runtime_groups[title] = group, rows
            layout.addWidget(group)

        self.checked_server = llamacpp.executable()
        self.llama_changes = RuntimeChanges("release")
        self.llama_target = QComboBox(accessibleName="llama.cpp version to install")
        self.llama_target.currentIndexChanged.connect(self.show_llama_changes)
        self.llama_target.hide()
        self.llama_update = QPushButton(objectName="runtimeAction")
        self.llama_update.clicked.connect(lambda: self.update_runtimes({"llama"}))
        self.llama_update.hide()
        self.llama_run = SetupRun(self.setup_log)
        self.llama_run.hide()
        self.llama_row = RuntimeRow("llama.cpp", self.check_llama, self.llama_update, changes=self.llama_changes,
                                    target=self.llama_target, progress=self.llama_run)
        self.choose_server = self.llama_row.menu.addAction("Choose llama-server…", self.choose_llama)
        self.llama_row.menu.addAction("View releases on GitHub ↗", lambda: QDesktopServices.openUrl(
            QUrl("https://github.com/ggml-org/llama.cpp/releases")))

        self.poly_installed = is_install(ROOT)
        self.poly_retry = False
        self.poly_changes = RuntimeChanges("commit")
        self.poly_update = QPushButton("Update…" if self.poly_installed else "Install…", objectName="runtimeAction")
        self.poly_update.clicked.connect(self.update_polystrata if self.poly_installed else self.install_managed)
        self.poly_row = RuntimeRow("PolyStrata", self.check_poly, self.poly_update, changes=self.poly_changes)
        self.poly_update.setVisible(not self.poly_installed)
        managed = managed_root()
        self.poly_install = self.poly_row.menu.addAction("Install separate copy…", self.install_managed)
        self.poly_install.setVisible(self.poly_installed and not (managed and is_install(managed)))

        def browse():
            self.switch_installation(Welcome.existing(self))

        roots = list(installations())
        if len(roots) > 1:
            menu = self.poly_row.menu.addMenu("Switch installation")
            self.poly_folder = menu.menuAction()
            for root in roots:
                name = "Studio-managed" if root == managed else "Existing"
                action = menu.addAction(f"{name} · {str(root).replace('&', '&&')}",
                                        lambda checked=False, d=root: self.switch_installation(d))
                action.setCheckable(True)
                action.setChecked(root == ROOT)
            menu.addSeparator()
            menu.addAction("Choose PolyStrata folder…", browse)
        else:
            self.poly_folder = self.poly_row.menu.addAction("Choose PolyStrata folder…", browse)
        self.poly_latest = None
        if self.poly_installed:
            self.poly_row.path.setText(str(ROOT))
            self.poly_row.path.setToolTip(f"Model folder · {data_dir(ROOT)}")
        else:
            self.poly_row.status.setText("Not installed")
            self.poly_row.versions.setText("Choose an existing folder or install a copy managed by PolyStudio.")

        self.strata_cards = ""
        self.strata_asset = None
        self.checked_strata = strata.executable()
        self.strata_update = QPushButton(objectName="runtimeAction")
        self.strata_update.hide()
        self.strata_update.clicked.connect(self.update_strata)
        self.strata_run = SetupRun(self.setup_log)
        self.strata_run.hide()
        self.strata_run.finished.connect(self.strata_updated)
        self.strata_row = RuntimeRow("Strata", self.refresh_strata, self.strata_update, progress=self.strata_run)
        self.choose_strata_action = self.strata_row.menu.addAction("Use existing Terminal…", self.choose_strata)
        self.group_runtimes()

        activity = QPlainTextEdit(readOnly=True, accessibleName="Activity")
        activity.setDocument(self.setup_log.document())
        activity.setFont(self.setup_log.font())
        log = QPushButton(icon("right"), " Activity", objectName="flat", checkable=True)
        log.hide()
        activity.hide()
        log.toggled.connect(activity.setVisible)
        log.toggled.connect(lambda opened: log.setIcon(icon("down" if opened else "right")))
        activity.textChanged.connect(lambda: log.setVisible(not activity.document().isEmpty()))
        activity.textChanged.connect(lambda: activity.moveCursor(QTextCursor.MoveOperation.End))
        layout.addWidget(log)
        layout.addWidget(activity)
        layout.addStretch()
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(page)
        return scroll

    def pending_runtime_updates(self):
        pending = set()
        if self.checked_server and self.llama_target.count() and not self.llama_run.running():
            pending.add("llama")
        if self.poly_latest and not self.updating_poly and not self.poly_retry:
            pending.add("poly")
        if self.checked_strata and self.strata_report and not self.strata_update.isHidden() and not self.strata_run.running():
            pending.add("strata")
        return pending

    def group_runtimes(self):
        # Keep rows in place until the checks settle, regardless of response order.
        if self.runtime_checks:
            return
        positions = dict.fromkeys(self.runtime_groups, 0)
        for row, installed, button in ((self.llama_row, self.checked_server, self.llama_update),
                                       (self.poly_row, self.poly_installed, self.poly_update),
                                       (self.strata_row, self.checked_strata, self.strata_update)):
            title = "Installed" if installed else "More runtimes"
            if installed and not button.isHidden() and row.retry.isHidden():
                title = "Updates"
            _, rows = self.runtime_groups[title]
            index = positions[title]
            if rows.indexOf(row) != index:
                rows.insertWidget(index, row)
                row.show()
            row.divider.setVisible(index > 0)
            positions[title] += 1
        for title, (group, _) in self.runtime_groups.items():
            group.setVisible(positions[title] > 0)

    def refresh_strata(self):
        if "strata" in self.runtime_checks or self.strata_run.running():
            return
        self.strata_asset = None
        self.strata_update.hide()
        self.strata_row.retry.hide()
        self.strata_row.path.clear()
        self.strata_row.versions.clear()
        target = strata.target()
        self.choose_strata_action.setVisible(bool(target))
        if not target:
            self.checked_strata = None
            self.strata_row.status.setText("Requires Apple silicon" if sys.platform == "darwin" else "Unavailable on this platform")
            self.strata_row.more.hide()
            self.group_runtimes()
            return
        self.strata_row.more.show()
        exe = strata.executable()
        if self.checked_strata != exe:
            self.strata_report = None
        self.checked_strata = exe
        self.runtime_checks.add("strata")
        self.strata_row.status.setText("Checking…")
        self.strata_row.path.setText(exe)
        self.update_buttons()

        def detect():
            return ", ".join(graphics_cards()), strata.version(exe) if exe else ""

        def detected(result):
            cards, version = result if not isinstance(result, Exception) else ("", "")
            self.strata_cards = cards
            self.strata_row.versions.setText(cards or ("Checking your GPU…" if exe else "Strata will check your GPU during installation."))
            self.strata_row.status.setText(f"{version} · Checking…" if version else "Checking…")
            self.background.run(lambda: strata.check(exe) if version else updates.strata_package(target),
                                lambda report: self.strata_checked(exe, version, report))

        self.background.run(detect, detected)

    def strata_checked(self, exe, version, report):
        self.runtime_checks.discard("strata")
        if exe != strata.executable():
            return self.refresh_strata()
        self.checked_strata = exe
        self.strata_row.path.setText(exe)
        self.strata_row.retry.setVisible(isinstance(report, Exception))
        self.strata_update.setText("Reinstall" if exe else "Install")
        if isinstance(report, Exception):
            self.strata_report = None
            status = "Couldn’t check for updates" if version else "Download unavailable"
            self.strata_row.versions.setText(" · ".join(filter(None, (self.strata_cards, str(report)))))
            self.strata_update.setVisible(bool(version))
        elif not version:
            self.strata_report = None
            self.strata_asset = report
            status = f"{report['size'] / 1e6:.0f} MB"
            self.strata_update.show()
        else:
            self.strata_report = report
            status, note, pending = strata.update_info(report)
            self.strata_row.versions.setText(" · ".join(filter(None, (self.strata_cards, note))))
            self.strata_update.setText("Update")
            self.strata_update.setVisible(pending)
            if self.cur in self.cards:
                self.show_profiles()
            if self.discover.selected():
                self.discover.size_changed(self.discover.sizes.currentItem())
        self.strata_row.status.setText(f"{version} · {status}" if version else status)
        self.group_runtimes()
        self.update_buttons()

    def update_strata(self):
        if not self.strata_update.isEnabled() or self.srv.get("source"):
            return
        if self.checked_strata != strata.executable():
            return self.refresh_strata()
        if self.strata_report:
            self.strata_row.status.setText("Updating…")
            self.strata_run.update_strata(self.checked_strata, self.strata_report)
            self.update_buttons()
            return
        self.install_strata()

    def install_strata(self, imported=None):
        folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)) / "polystudio/strata"

        def finished(result):
            if self.strata_run.stopping:
                return self.refresh_strata()
            if isinstance(result, Exception):
                QMessageBox.warning(self, "Strata", f"Couldn’t install Strata. Your selection is unchanged.\n{result}")
                return self.refresh_strata()
            exe, version, report = result
            QSettings("polystrata", "manager").setValue(strata.SETTINGS_KEY, str(exe))
            self.strata_checked(str(exe), version, report)
            self.refresh_models()
            if imported and strata.compatible(report):
                self.import_gguf(imported, "Strata")

        self.strata_update.hide()
        self.strata_row.status.setText("Installing…")
        prepare = functools.partial(updates.install_strata, folder, asset=self.strata_asset)
        self.fetch_release(self.strata_run, "Strata", prepare, finished)

    def strata_updated(self, code, _config):
        run = self.strata_run
        run.hide()
        if not run.stopping and (code or run.result):
            QMessageBox.warning(self, "Strata", (run.result or {}).get("message") or run.detail.text())
        self.refresh_strata()
        if not self.updating_poly:
            self.refresh_models()

    def choose_strata(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose Strata Terminal", strata.executable() or str(Path.home()),
                                              "Strata Terminal (strata strata.exe strata.cmd strata.bat)")
        if not path:
            return False
        if not shutil.which(path) or not strata.version(path):
            QMessageBox.warning(self, "PolyStudio", "Choose the Strata Terminal command that runs strata launch.")
            return False
        QSettings("polystrata", "manager").setValue(strata.SETTINGS_KEY, path)
        self.refresh_strata()
        self.refresh_models()
        return True

    def ensure_executable(self, backend):
        if backend.executable():
            return True
        if backend is strata:
            self.pages.setCurrentIndex(3)
            return False
        return self.choose_llama()

    def choose_llama(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose llama-server", llamacpp.executable() or str(Path.home()),
                                              "llama-server (llama-server llama-server.exe)")
        if not path:
            return False
        if not os.access(path, os.X_OK) or not Path(path).is_file():
            QMessageBox.warning(self, "PolyStudio", "Select an executable llama-server file.")
            return False
        llamacpp.set_executable(path)
        self.check_llama()
        self.refresh_models()
        return True

    def install_managed(self):
        dialog = Welcome(self)
        if dialog.exec():
            self.switch_installation(dialog.target)
        dialog.deleteLater()

    def switch_installation(self, root):
        if not root or root == ROOT or self.busy() or self.downloading():
            return
        if not is_install(root):
            QMessageBox.warning(self, "PolyStudio", f"Installation missing at {root}.")
            return
        self.poll()
        if self.srv.get("source"):
            QMessageBox.information(self, "PolyStudio", "Stop the server before switching installations.")
            return
        if not self.confirm_edits():
            return
        self.timer.stop()
        self.update_timer.stop()
        self.background.ready.disconnect()
        self.discover.background.ready.disconnect()
        set_root(root)
        open_manager(self)

    def shared_models(self):
        """Only offer complete GGUFs that this installation doesn't already use."""
        seen = {model_key(p, c) for p, c in self.cfgs}
        for root in installations():
            if root == ROOT:
                continue
            for p, c in configs(root / "terminal"):
                model = model_path(c)
                if not model or not model.lower().endswith(".gguf") or "--pack" in c["args"]:
                    continue
                path = p.parent / (c.get("cwd") or "") / model
                key = model_key(p, c)
                if key not in seen and all(f.is_file() for f in shards(path)):
                    seen.add(key)
                    yield path

    def reuse_model(self, path):
        if self.busy():
            return
        if not self.before_setup(f"Use {path} with PolyStrata? PolyStrata will create local settings and use "
                                 "the existing model files. It may download or build the engine."):
            return
        self.discover.start_setup(("reuse", str(path)), Path(path).name, ["--custom-gguf", str(path), "--yes", "--no-start"])
        self.update_buttons()

    def installed_files(self):
        return {Path(m).name for _, c in self.cfgs if (m := model_path(c))}

    def browse_image_models(self):
        self.pages.setCurrentWidget(self.images)
        self.images.find_model()

    def show_discover(self):
        self.pages.setCurrentIndex(1)
        self.discover.load()

    def model_added(self, config):
        self.refresh_models()
        if config and Path(config) in self.cards:
            self.choose_config(Path(config))
        self.notice.setText("Model added to My models.")
        self.notice.show()

    def check_runtime_page(self, index):
        if index == 3 and (self.runtime_checked is None or time.monotonic() - self.runtime_checked > 3600):
            self.refresh_strata()
            if not self.llama_run.running():
                self.check_llama()
            if not self.proc:
                self.check_poly()
            self.runtime_checked = time.monotonic()

    def check_runtimes(self):
        self.refresh_strata()
        self.check_llama()
        self.check_poly()
        self.runtime_checked = time.monotonic()

    def check_poly(self):
        if not is_install(ROOT) or "poly" in self.runtime_checks:
            return
        self.runtime_checks.add("poly")
        self.poly_row.retry.hide()
        self.poly_update.hide()
        self.poly_changes.set_changes([])
        self.poly_latest = None
        self.poly_row.versions.clear()
        self.poly_row.status.setText("Checking…")
        self.update_buttons()
        root = ROOT

        def installed(version):
            local = version if isinstance(version, str) and version else "Version unknown"
            self.poly_row.status.setText(f"{local} · Checking…")
            self.poly_row.versions.setText(f"Installed · {local}")

            def checked(result):
                self.runtime_checks.discard("poly")
                if isinstance(result, Exception):
                    status = f"{local} · Couldn’t check for updates"
                    self.poly_row.retry.setVisible(not self.poly_retry)
                else:
                    status, self.poly_latest, changes = result
                    self.poly_changes.set_changes(changes)
                    if self.poly_latest:
                        latest = self.poly_latest if self.poly_latest.startswith("v") else f"commit {self.poly_latest[:9]}"
                        self.poly_row.versions.setText(f"Installed · {local}      Latest · {latest}")
                        if self.poly_latest != updates.TESTED_POLY:
                            status += " · Not verified with PolyStudio"
                if self.poly_retry:
                    status = "Update incomplete · See Activity"
                self.poly_update.setText("Retry setup" if self.poly_retry else "Update…")
                self.poly_row.status.setText(status)
                self.poly_update.setVisible(self.poly_retry or bool(self.poly_latest))
                self.group_runtimes()
                self.update_buttons()

            self.background.run(lambda: updates.poly_status(root), checked)

        self.background.run(lambda: updates.poly_version(root), installed)

    def show_llama_changes(self):
        target = self.llama_target.currentData()
        if not target or not self.checked_server or target not in self.llama_titles:
            self.llama_changes.set_changes([])
            return
        self.llama_changes.set_changes([(f"b{v}", title) for v, title in self.llama_titles.items() if v <= target])

    def check_llama(self):
        exe = llamacpp.executable()
        self.checked_server = exe
        self.llama_row.retry.hide()
        self.llama_row.path.setText(exe or "Choose an existing llama-server or install a build for this computer.")
        self.llama_update.hide()
        self.llama_target.clear()
        self.llama_target.hide()
        self.llama_row.status.show()
        tested = f"Tested with PolyStudio · b{updates.TESTED_LLAMA} ({updates.LLAMA_TEST_SCOPE})"
        self.llama_row.versions.setText(tested)
        self.runtime_checks.add("llama")
        self.llama_row.status.setText("Checking…")
        self.update_buttons()

        def installed(build):
            if exe != self.checked_server:
                return
            local = f"b{build}" if isinstance(build, int) else "Version unknown" if exe else "Not installed"
            self.llama_row.status.setText(f"{local} · Checking…")

            def checked(result):
                if exe != self.checked_server:
                    return
                self.runtime_checks.discard("llama")
                if isinstance(result, Exception):
                    self.llama_retry_at = updates.github_retry_at(result)
                if result is None or isinstance(result, Exception):
                    status = "GitHub rate limit reached" if self.llama_retry_at else "Couldn’t check for updates"
                    self.llama_row.retry.show()
                else:
                    latest, self.llama_choices, self.llama_titles = result
                    status = "Up to date" if build == latest else ""
                    warning = "" if latest == updates.TESTED_LLAMA else " (untested)"
                    self.llama_row.versions.setText(f"{tested}      Latest nightly · b{latest}{warning}")
                    for version in self.llama_choices:
                        if not exe or (isinstance(build, int) and version > build):
                            label = "Tested" if version == updates.TESTED_LLAMA else "Untested nightly"
                            prefix = f"{local} → " if exe else ""
                            self.llama_target.addItem(f"{prefix}b{version} · {label}", version)
                    if self.llama_target.count():
                        self.llama_row.status.setText(self.llama_target.currentText())
                        self.llama_row.status.setVisible(self.llama_target.count() == 1)
                        self.llama_target.setVisible(self.llama_target.count() > 1)
                        self.llama_update.setText("Update…" if exe else "Install…")
                        self.llama_update.show()
                    elif not exe or (isinstance(build, int) and latest > build):
                        status = "No matching download yet"
                if not self.llama_target.count():
                    self.llama_row.status.setText(f"{local} · {status}" if status else local)
                self.group_runtimes()
                self.update_buttons()

            if self.llama_retry_at > time.time():
                checked(None)
            else:
                self.background.run(lambda: updates.llama_release(build if isinstance(build, int) else None, exe), checked)

        if exe:
            self.background.run(lambda: updates.llama_build(exe), installed)
        else:
            installed(None)

    def update_runtimes(self, targets):
        # Confirm the entire batch before starting any worker.
        summary = []
        if "poly" in targets:
            summary.append(self.poly_update_question())
        if "strata" in targets:
            summary.append("Update Strata Terminal and installed engines?")
        if "llama" in targets:
            build = self.llama_target.currentData()
            exe = self.checked_server
            asset = self.choose_llama_build(exe, build, summary)
            if not asset:
                return
        elif QMessageBox.question(self, "Update all runtimes", "\n".join(summary)) != QMessageBox.StandardButton.Yes:
            return
        if self.srv.get("source") or self.maintenance_busy() or self.downloading():
            return
        if len(targets) > 1 and not targets <= self.pending_runtime_updates():
            return
        if "llama" in targets and exe != llamacpp.executable():
            return self.check_llama()
        if "strata" in targets and self.checked_strata != strata.executable():
            return self.refresh_strata()
        if "poly" in targets:
            self.start_poly_update()
        if "strata" in targets:
            self.update_strata()
        if "llama" in targets:
            self.install_llama(exe, build, asset)

    def choose_llama_build(self, exe, build, summary):
        choices = self.llama_choices[build]
        labels = [f"{name}  ·  {(a['size'] + a.get('cudart', {}).get('size', 0)) / 1e6:.0f} MB"
                  for name, a in choices.items()]
        dialog = QInputDialog(self)
        dialog.finished.connect(dialog.deleteLater)
        dialog.setWindowTitle("Update all runtimes" if summary else "Update llama.cpp" if exe else "Install llama.cpp")
        warning = "" if build == updates.TESTED_LLAMA else "This nightly hasn’t been tested with PolyStudio.\n"
        prompt = (f"{warning}Choose a llama.cpp b{build} build for your hardware.\n"
                  "PolyStudio will keep the previous files and use the new server.")
        dialog.setLabelText("\n\n".join([*summary, prompt]))
        dialog.setComboBoxItems(labels)
        dialog.setTextValue(labels[updates.preferred_build(exe, choices)])
        dialog.setOkButtonText("Update all" if summary else "Download and use")
        if dialog.exec():
            return list(choices.values())[labels.index(dialog.textValue())]

    def install_llama(self, exe, build, asset):
        folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)) / "polystudio"

        def finished(result):
            if self.llama_run.stopping:
                return
            if isinstance(result, Exception):
                QMessageBox.warning(self, "llama.cpp", f"Couldn’t install b{build}. Your selection is unchanged.\n{result}")
            elif (not self.srv.get("source") or not is_llama(self.srv)) and exe == llamacpp.executable():
                llamacpp.set_executable(result)
                if not self.updating_poly:
                    self.refresh_models()
                self.check_llama()
            else:
                QMessageBox.information(self, "llama.cpp", f"Server selection changed. The new build is at {result}.")

        self.fetch_release(self.llama_run, f"llama.cpp b{build}", functools.partial(updates.install_llama, folder, build, asset),
                           finished)

    def fetch_release(self, run, label, prepare, finished):
        run.fetching, run.stopping, run.last = True, False, None
        run.stop_btn.show()
        run.set_step(f"Downloading {label}")
        run.detail.clear()
        run.bar.setRange(0, 0)
        run.show()
        self.update_buttons()

        def progress(done, total):
            run.progress.emit({"event": "progress", "label": label, "done_bytes": done, "total_bytes": total})
            if done == total:
                run.progress.emit({"event": "ok", "message": "Verifying the download…"})

        def done(result):
            run.fetching = False
            run.hide()
            self.update_buttons()
            finished(result)

        self.background.run(lambda: prepare(progress, lambda: run.stopping), done)

    def setup_studio_dialog(self):
        self.studio_dialog = QDialog(self, windowTitle="PolyStudio updates")
        layout = QVBoxLayout(self.studio_dialog)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        title = QLabel("PolyStudio", objectName="title")
        title.setFixedWidth(500)
        layout.addWidget(title)
        self.app_status = QLabel("Checking…", wordWrap=True, textFormat=Qt.TextFormat.RichText)
        layout.addWidget(self.app_status)
        self.channel = QComboBox(accessibleName="PolyStudio update source")
        self.channel.addItems(["Releases", "Git commits"])
        checkout = (STUDIO / ".git").exists()
        self.channel.setVisible(checkout)
        if checkout and QSettings("polystrata", "manager").value("studioUpdates") == "git":
            self.channel.setCurrentIndex(1)
        self.channel.activated.connect(self.change_channel)
        self.update_btn = QPushButton("Update PolyStudio", objectName="primary")
        self.update_btn.clicked.connect(self.update_studio)
        self.update_btn.hide()
        app_link = QPushButton("View releases on GitHub ↗", objectName="linkbtn")
        app_link.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(f"https://github.com/{updates.STUDIO_REPO}/releases")))
        source = QLabel("Update source", objectName="caption")
        source.setVisible(checkout)
        row = QHBoxLayout()
        row.addWidget(source)
        row.addWidget(self.channel)
        row.addStretch()
        row.addWidget(app_link)
        layout.addLayout(row)
        self.update_note = QLabel(wordWrap=True, objectName="muted")
        layout.addWidget(self.update_note)
        self.release = self.pending_update = None
        self.has_studio_update = False
        self.studio_run = SetupRun(self.setup_log)
        self.studio_run.hide()
        layout.addWidget(self.studio_run)
        self.changes = Readme(height_limit=230)
        self.changes.setAccessibleName("Available PolyStudio changes")
        self.changes.hide()
        layout.addWidget(self.changes)
        self.app_check_btn = QPushButton(icon("refresh"), " Check for updates")
        self.app_check_btn.clicked.connect(self.check_updates)
        close = QPushButton("Close")
        close.clicked.connect(self.studio_dialog.reject)
        close.setDefault(True)
        actions = QHBoxLayout()
        actions.addWidget(self.app_check_btn)
        actions.addStretch()
        actions.addWidget(close)
        actions.addWidget(self.update_btn)
        layout.addLayout(actions)

    def change_channel(self):
        QSettings("polystrata", "manager").setValue("studioUpdates", "git" if self.channel.currentIndex() else "releases")
        self.check_updates()

    def check_updates(self):
        if self.checking or self.proc or self.studio_run.running():
            return
        self.checking = True
        self.app_status.setText("Checking…")
        self.update_buttons()
        commits = self.channel.currentIndex()
        checkout = (STUDIO / ".git").exists()
        self.update_note.setText("Check the current branch for new commits. Updates use fast-forward only." if commits else
                                 "Update this checkout to the latest published release." if checkout else
                                 "PolyStudio checks hourly and asks before installing and restarting.")

        def installed(version):
            self.app_version = version or "Version unknown"
            update_status(self.app_status, self.app_version, "Checking…")
            check = studio_changes if commits else lambda: updates.studio_release(version, STUDIO if checkout else None)
            self.background.run(check, self.show_updates)

        self.background.run(lambda: updates.version(STUDIO), installed)

    def show_updates(self, result):
        self.checking = False
        self.release = None
        changes = ""
        if isinstance(result, Exception):
            status = "Couldn’t check for updates"
        elif self.channel.currentIndex():
            status, changes = result
        else:
            status, self.release = result
        update_status(self.app_status, self.app_version, status)
        if self.release:
            tag, _, notes = self.release
            self.changes.show_markdown(f"### Release notes · {tag}\n\n{notes or 'No release notes published.'}",
                                       f"https://github.com/{updates.STUDIO_REPO}/blob/{tag}/")
        else:
            self.changes.setPlainText(changes)
        self.has_studio_update = bool(changes or self.release)
        short = re.sub(r"-(\d+)-g[0-9a-f]+$", r" + \1", self.app_version)
        self.studio_btn.setText(f"PolyStudio {short}" + ("\nUpdate available" if self.has_studio_update else ""))
        self.studio_btn.setIcon(icon("update", ACCENT) if self.has_studio_update else icon("right", GREY))
        self.update_buttons()

    def poly_update_question(self):
        warning = "" if self.poly_latest and self.poly_latest == updates.TESTED_POLY else (
            "\nCompatibility with this PolyStrata update hasn’t been verified.")
        return f"Update PolyStrata in {ROOT}?{warning}"

    def update_polystrata(self):
        running = self.srv.get("loaded") if runtime(self.srv) is polystrata else None
        if self.before_setup(self.poly_update_question()):
            self.start_poly_update(running)

    def start_poly_update(self, running=None):
        def after(code):
            self.updating_poly = False
            self.poly_retry = bool(code or self.poly_retry)
            self.check_poly()
            if not code and self.poly_retry:
                QMessageBox.information(self, "PolyStudio", "PolyStrata kept the previous engine. See Activity for details.")
            if running and not code and not self.srv.get("source") and not self.busy(polystrata):
                self.refresh_models()
                if running in self.cards:
                    self.choose_config(running)
                    if self.cur == running:
                        self.start()

        self.updating_poly = True
        self.poly_retry = False
        self.poly_tail = ""
        self.poly_row.status.setText("Updating…")
        self.run("setup", ["--update"], "Update PolyStrata", then=after)

    def download_studio(self, tag, asset):
        parent = STUDIO.parents[2] if sys.platform == "darwin" else STUDIO.parent if WINDOWS else STUDIO
        try:
            work = Path(tempfile.mkdtemp(prefix=".polystudio-", dir=parent))
        except OSError as e:
            QMessageBox.warning(self, "PolyStudio", f"Can’t write to the installation folder.\n{e}")
            return

        # Closing mid-download can stop the event loop before finished runs.
        cleanup = atexit.register(functools.partial(shutil.rmtree, work, ignore_errors=True))

        def finished(result):
            atexit.unregister(cleanup)
            installed = False
            try:
                if self.studio_run.stopping:
                    return
                if isinstance(result, Exception):
                    QMessageBox.warning(self, "PolyStudio", f"Couldn’t prepare the update.\n{result}")
                elif QMessageBox.question(self, "PolyStudio", f"Install PolyStudio {tag} and restart the app now?") \
                        == QMessageBox.StandardButton.Yes:
                    self.pending_update = result
                    installed = self.close()  # Check for unsaved edits before replacing files.
            finally:
                self.pending_update = None
                if installed or not any(work.glob("previous-*")):
                    cleanup()

        self.fetch_release(self.studio_run, f"PolyStudio {tag}", functools.partial(updates.stage_studio, work, tag, asset),
                           finished)

    def update_studio(self):
        args = ["-C", str(STUDIO), "pull", "--ff-only"]
        if not self.channel.currentIndex():
            if not self.release:
                return
            tag, asset, _ = self.release
            if asset:
                return self.download_studio(tag, asset)
            ref = f"refs/tags/{tag}"
            args.extend(["--no-rebase", updates.STUDIO_GIT, f"{ref}:{ref}"])

        def after(code):
            if code:
                self.update_note.setText("Update failed. See Activity in the main window for details.")
                return
            if studio_code() != STUDIO_CODE and QMessageBox.question(
                    self, "PolyStudio", "PolyStudio was updated. Restart it now?") == QMessageBox.StandardButton.Yes:
                if self.close():
                    QProcess.startDetached(sys.executable, sys.orig_argv[1:])
                    return
            self.check_updates()

        self.update_note.setText("Updating PolyStudio…")
        self.run("git", args, "Update PolyStudio", refresh=False, then=after)

    def add_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose the first model file", self.file_dialog_dir(),
                                              "Model files (*.gguf *.strata)")
        if not path:
            return
        if path.lower().endswith(".strata"):
            return self.import_gguf(path, "Strata")
        absent = [f.name for f in shards(path) if not f.is_file()]
        if absent:
            QMessageBox.warning(self, "PolyStudio", "That folder doesn't have every file of the model:\n" + "\n".join(absent))
            return
        arch = gguf_meta(path).get("general.architecture")
        if not arch:
            QMessageBox.warning(self, "Import GGUF", "Couldn’t read the model architecture. Choose the first GGUF file.")
            return
        choices = self.import_runtimes(arch)
        progress = QProgressDialog("Checking installed runtimes…", "Cancel", 0, 0, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.show()

        def done(result):
            progress.deleteLater()
            if progress.wasCanceled():
                return
            progress.hide()
            if isinstance(result, Exception):
                return QMessageBox.warning(self, "Import GGUF", str(result))
            if llamacpp.NAME in choices and not llamacpp.tokenizer():
                result.append(llamacpp.NAME)
            if result:
                return self.choose_import(path, result)
            if not llamacpp.executable():
                QMessageBox.information(self, "Import GGUF", "No installed runtime accepted this file. Set up llama.cpp under Runtimes.")
                self.pages.setCurrentIndex(3)
            else:
                QMessageBox.warning(self, "Import GGUF", "No installed runtime accepted this GGUF. Check the model files and runtime versions.")

        self.background.run(lambda: checked_runtimes(path, choices), done)

    def choose_import(self, path, choices):
        name = choices[0]
        if len(choices) > 1:
            preferred = self.discover.default_runtime()
            index = next((i for i, n in enumerate(choices) if n.lower() == preferred), 0)
            name, ok = QInputDialog.getItem(self, "Import GGUF", "Runtime", choices, index, False)
            if not ok:
                return
        if name == llamacpp.NAME and not llamacpp.tokenizer() and QMessageBox.question(
                self, "Import GGUF", "This installation has no llama-tokenize to check model support. Import with llama.cpp anyway?"
        ) != QMessageBox.StandardButton.Yes:
            return
        self.import_gguf(path, name)

    def import_gguf(self, path, runtime):
        backend = RUNTIMES[runtime]
        if backend is polystrata:
            return self.setup(["--custom-gguf", path, "--yes", "--no-start"], "Add model to PolyStrata")
        if backend is strata and not strata.compatible(self.strata_report):
            self.pages.setCurrentIndex(3)
            return
        if backend is strata and not strata.executable():
            self.pages.setCurrentIndex(3)
            if not strata.target() or self.busy() or self.downloading() or self.srv.get("source"):
                return
            answer = QMessageBox.question(self, "Install Strata", "Install Strata and continue adding this model?")
            if answer == QMessageBox.StandardButton.Yes:
                self.install_strata(path)
            return
        if self.ensure_executable(backend):
            if backend is strata:
                if self.launching:
                    return
                self.launching = strata.Launch()
                self.poll()
                return self.background.run(lambda: strata.register(path, self.launching),
                                           lambda result: self.strata_done(None, result))
            try:
                self.model_added(backend.register(path))
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, "PolyStudio", str(e))

    def remove_model(self):
        p, c = self.selected()
        if not c:
            return
        name = f"{label_of(p, c)} · {runtime(c).NAME} · {profile_context(c)}"
        dest = p.parent / "removed-configs"
        if QMessageBox.question(self, "PolyStudio", f"Remove {name} from the list?\n"
                                         f"Its model files stay on disk. Settings move to {dest}.") \
                != QMessageBox.StandardButton.Yes:
            return
        if self.srv.get("loaded") == p and self.stop_server() is False:
            return
        dest.mkdir(exist_ok=True)
        scripts = [] if c.get("runtime") else [TERM / f"run-{p.stem.removeprefix('strata-')}.{x}" for x in ("sh", "bat")]
        for f in (p, *scripts):
            if f.exists():
                f.replace(dest / f.name)
        self.refresh_models()

    def mousePressEvent(self, e):                       # the mouse's back button
        if e.button() == Qt.MouseButton.BackButton:
            self.pages.setCurrentIndex(0)

    def confirm_edits(self):
        if self.dirty():
            b = QMessageBox.question(self, "PolyStudio", "Save your changes before continuing?",
                                     QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                                     | QMessageBox.StandardButton.Cancel)
            return b == QMessageBox.StandardButton.Discard or (b == QMessageBox.StandardButton.Save and self.save())
        return True

    def closeEvent(self, e):
        if self.images.file_tasks:
            e.ignore()
            if QMessageBox.question(self, "Images", "Stop image downloads and file checks and close Studio?\n"
                                    "Partial downloads can resume later.") == QMessageBox.StandardButton.Yes:
                for _, stop in self.images.file_tasks.values():
                    stop.set()
                if self.images.file_tasks:
                    self.images.files_finished.connect(self.close, Qt.ConnectionType.SingleShotConnection)
                else:
                    QTimer.singleShot(0, self.close)
            return
        if self.images.active:
            e.ignore()
            self.pages.setCurrentWidget(self.create if self.create.busy else self.images)
            question = "Cancel current and queued image work and close Studio?"
            if QMessageBox.question(self, "Images", question) == QMessageBox.StandardButton.Yes:
                if self.images.active:
                    self.images.cancel(all_runs=True)
                    self.images.finished.connect(self.close, Qt.ConnectionType.SingleShotConnection)
                else:
                    QTimer.singleShot(0, self.close)
            return
        if self.launching:
            e.ignore()
            if self.launching.cancelled or QMessageBox.question(
                    self, "PolyStudio", "Cancel the Strata task and close?") == QMessageBox.StandardButton.Yes:
                if self.launching:
                    self.close_after_cancel = True
                    self.cancel_strata()
                else:
                    self.close()
            return
        if self.proc:
            QMessageBox.information(self, "PolyStudio", "Wait for the update or setup to finish before closing.")
            e.ignore()
            return
        active = [run for run in (self.pictures_run, self.draft_run, self.llama_run, self.strata_run, self.studio_run,
                                  *self.discover.runs.values()) if run.running()]
        if active:
            n = len(active)
            what = "A download or setup is" if n == 1 else f"{n} downloads or setups are"
            if QMessageBox.question(self, "PolyStudio", f"{what} still running. Stop {'it' if n == 1 else 'them'} and close? "
                                    "Model downloads can resume later.") != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            for run in active:
                run.stop(wait=True)
        if not self.confirm_edits():
            e.ignore()
            return
        self.benchmarks.cancel()
        st = QSettings("polystrata", "manager")
        st.setValue("geometry", self.saveGeometry())
        st.setValue("workspace", self.workspace.saveState())
        st.setValue("split", self.split.saveState())
        st.setValue("vsplit", self.vsplit.saveState() if self.log_toggle.isChecked() else self.open_log_state)
        if self.pending_update:
            st.sync()
            try:
                updates.install_studio(STUDIO, self.pending_update)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "PolyStudio", f"Couldn’t install the update.\n{error}")
                e.ignore()
                return
        self.close_chat()
        self.images.release()
        e.accept()


def open_manager(previous=None):
    QApplication.instance().manager = w = Manager(previous.benchmarks if previous else None)
    if previous:
        previous.images.release()
        previous.close_chat()
        w.restoreGeometry(previous.saveGeometry())
        previous.hide()
        previous.deleteLater()
    w.show()
    w.discover.load()                                   # read in the background now, so the Download page opens at once
    if not w.cfgs:
        w.show_discover()


if __name__ == "__main__":
    if WINDOWS and not sys.flags.utf8_mode:     # UTF-8 files and output, not the Windows code page; children inherit it
        os.environ["PYTHONUTF8"] = "1"
        subprocess.Popen([sys.executable, *sys.orig_argv[1:]])
        sys.exit()
    if WINDOWS:       # no console of our own: Qt then gives setup a hidden one, and Ctrl+C there doesn't reach this app
        import ctypes
        ctypes.windll.kernel32.FreeConsole()
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)  # lazy Qt WebEngine import
    app = QApplication(sys.argv)
    app.setApplicationName("PolyStudio")
    sys.excepthook = lambda *e: traceback.print_exception(*e)   # PyQt6 would close the app on an error in any callback
    app.setStyle("Fusion")                              # draws every widget itself, so the dark theme looks the same on any desktop
    app.setDesktopFileName("polystrata-studio")
    app.setWindowIcon(QIcon(str(Path(__file__).resolve().with_name("polystudio.svg"))))
    app.setStyleSheet(style())
    open_manager()
    sys.exit(app.exec())
