"""Base Strata Terminal owns its engines, launch presets and detached servers."""
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
from PyQt6.QtCore import QSettings

import profiles
from model_files import by_flag, model_path
from schema import INKLING, QWEN4, Setting

NAME = "Strata"
REPO = "Niko1221/Strata"
FEED = f"https://github.com/{REPO}/releases/latest/download"
SETTINGS_KEY = "strata/exe"
# Terminal 0.2.35's GGUF importer checks architecture first, then the exact build.
GGUF_ARCHS = {*INKLING, *QWEN4, "qwen35moe", "hy_v4_flash", "nemochonk"}
QWEN4_SPLIT = re.compile(r"Qwen4-35B-A3B-(UD-(?:IQ4_XS|IQ3_XXS|Q4_K_XL))-00001-of-00002\.gguf", re.IGNORECASE)
SECTIONS = [
    ("Model", [
        Setting("--context", "Context size", "int", "8192 tokens", "Maximum tokens in a conversation, including the reply. Minimum 1,024."),
        Setting("--parallel", "Parallel requests", "int", "1", "More simultaneous requests can require more memory."),
        Setting("--vision", "Read pictures", "choice", "off", "Strata may download a picture reader on first use.",
                choices=("off", "on", "gpu", "cpu")),
        Setting("--drafting", "Draft method", "choice", "auto", "Available methods depend on the Strata engine.",
                choices=("auto", "mtp", "dflash2", "off")),
    ]),
    ("Server", [Setting("cfg:port", "Port", "int", "8082", "Strata listens only on this computer.")]),
]


def target():
    machine = platform.machine().lower()
    if sys.platform == "win32":
        machine = os.getenv("PROCESSOR_ARCHITEW6432", machine).lower()
        return "windows-x86_64" if machine in ("amd64", "x86_64") else ""
    if sys.platform == "darwin":
        return "macos-arm64" if machine in ("arm64", "aarch64") else ""
    if sys.platform == "linux":
        if machine in ("amd64", "x86_64"):
            return "linux-x86_64"
    return ""


def executable():
    if not target():
        return ""
    saved = QSettings("polystrata", "manager").value(SETTINGS_KEY)
    if saved and (exe := shutil.which(saved)):
        return exe
    if os.name == "nt":
        local = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local")
        installed = local / "Strata/terminal/current/bin/strata.cmd"
    else:
        installed = Path.home() / ".local/bin/strata"
    return shutil.which("strata") or shutil.which(str(installed)) or ""


def compatible(report):
    if not report:
        return True
    engine = report["engine"]
    return bool(engine.get("installed") or report.get("shape_engines")
                or engine["status"] not in ("none-for-this-pc", "wrong-make", "not-in-feed"))


def cli(exe, *args):
    # Avoid passing model paths through cmd.exe when Terminal ships its own Python.
    path = Path(exe)
    if path.name.lower() == "strata.cmd":
        root = path.parent.parent
        python = root / "python/python.exe"
        if python.is_file() and (root / "strata.py").is_file():
            return [str(python), "-E", "-s", "-X", "utf8", str(root / "strata.py"), *args]
    return [str(exe), *args]


def catalog(exe):
    """Use Terminal's own install discovery, hardware check and model table."""
    root = Path(exe).resolve().parent.parent
    python = root / ("python/python.exe" if os.name == "nt" else "python/bin/python3")
    if not (root / "tools/strata_mcp.py").is_file() or not python.is_file():
        raise ValueError("Choose a full Strata Terminal installation under Runtimes.")
    script = """\
import json
from strata_cli.launch.catalog import Catalog
c = Catalog()
print(json.dumps(dict(c.mcp.Tools(c.strata).strata_models(), data_dir=str(c.data_dir()))))
"""
    result = subprocess.run([str(python), "-E", "-s", "-X", "utf8", "-c", script], cwd=root,
                            capture_output=True, encoding="utf-8", timeout=120,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Terminal could not read the model list.")
    return json.loads(result.stdout)


def version(exe):
    try:
        text = subprocess.run(cli(exe, "--version"), capture_output=True, encoding="utf-8", errors="replace", timeout=12,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    match = re.search(r"^strata (\S+)", text, re.MULTILINE)
    return match[1] if match else ""


def check(exe):
    report = run([exe, "update", "--check", "--json", "--feed", FEED], timeout=90)
    if (not report.get("feed", {}).get("trusted_by") or not report.get("hardware")
            or not all(report.get(k, {}).get("status") for k in ("engine", "control"))):
        raise ValueError("Strata did not return a verified release and hardware report.")
    return report


def update_info(report):
    engine = report["engine"]
    parts = [report["control"], engine, *report.get("shape_engines", [])]
    pending = [p for p in parts if p["status"] in ("available", "failed-before")
               or (p["status"] == "install" and p.get("damaged"))]
    size = sum(p.get("download_bytes", 0) for p in pending)
    status = "Update available" if pending else "Up to date"
    if size:
        status += f" · {size / 1e6:.0f} MB"
    backend = (report["hardware"].get("backend") or "").upper().replace("METAL", "Metal")
    notes = [backend] if backend else []
    if engine.get("installed"):
        notes.append(f"Engine {engine['installed']['version']}")
    if engine["status"] == "install" and not engine.get("damaged"):
        notes.append("The engine downloads when you first start a model.")
    if not compatible(report):
        notes.append(engine.get("note") or "No matching engine for this GPU and driver. Try llama.cpp.")
        if not pending:
            status = "No matching engine"
    if engine["status"] == "failed-before":
        notes.append("The new engine failed its last test. Updating will try it again.")
    if report["control"]["status"] == "not-in-feed" and not pending:
        status = "No Terminal update for this platform"
    return status, " · ".join(notes), bool(pending)


def update_args(exe, report):
    args = cli(exe, "update", "--yes", "--output", "jsonl", "--feed", FEED)
    # First launch chooses the engine for the actual model.
    engine = report["engine"]
    if engine["status"] == "failed-before":
        args.append("--force")
    if not engine.get("installed") and not engine.get("damaged") and not report.get("shape_engines"):
        args.append("--no-engine")
    return args


def log_path(profile):
    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local") / "Strata"
    else:
        base = Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state") / "strata"
    return Path(os.getenv("STRATA_RUNTIME_DIR") or base / "runtime") / f"{profile}.server.log"


def profiles_dir():
    return profiles.folder("strata")


def configs():
    return profiles.configs(profiles_dir(), "base", NAME, executable(), 8082, "preset")


def accepts_gguf(path):
    # These builds need the explicit family and size supplied by command().
    if QWEN4_SPLIT.fullmatch(Path(path).name):
        plan({"exe": executable(), "preset": "polystudio-check", "port": 8082, "args": ["--model", path]})
        return True
    preview = run([executable(), "models", "import", "--plan", "--json", path], timeout=15)["plan"]
    return bool(preview.get("candidate_selection")) and not preview.get("issues")


def register(path, launch=None, *, build=None):
    if not build and Path(path).suffix.lower() not in (".gguf", ".strata"):
        raise ValueError("Choose a GGUF or Strata model.")

    def config(model, alias):
        c = dict(runtime=NAME, exe=executable(), preset="polystudio-" + alias[-10:],
                 args=["--model", model, "--context", "8192"], port=8082)
        if build:
            c["catalog"] = build
        else:
            plan(c, launch)
        return c
    return profiles.register(path, profiles_dir(), "base", configs(), config)


def installed_model(path):
    if not path:
        raise ValueError("Strata did not report a model configuration. Check Activity.")
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if not (model := model_path(cfg)):
        raise ValueError("The Strata configuration does not identify a model file.")
    return Path(path).parent / (cfg.get("cwd") or "") / model


def settings(c):
    flags = by_flag(c["args"])
    values = {k: v[-1] for k, v in flags.items() if k != "--model"}
    values["cfg:port"] = str(c["port"])
    return {s.key: values[s.key] for _, rows in SECTIONS for s in rows
            if s.key in values and values[s.key] != s.default.removesuffix(" tokens")}, []


def updated(c, values, other):
    if other:
        raise ValueError("Use the Strata settings to change launch options.")
    port = int(values.get("cfg:port", 8082))
    if not 1 <= port <= 65535:
        raise ValueError("Choose a port from 1 to 65535.")
    if not 1 <= int(values.get("--parallel", 1)) <= 64:
        raise ValueError("Choose 1 to 64 parallel requests.")
    if int(values.get("--context", 8192)) < 1024:
        raise ValueError("Strata needs a context size of at least 1,024 tokens.")
    args = ["--model", model_path(c), "--context", values.get("--context", "8192")]
    for key in ("--parallel", "--vision", "--drafting"):
        if key in values:
            args.extend([key, values[key]])
    return dict(c, args=args, port=port)


def preparation_note(c):
    if Path(model_path(c)).name.lower() == "qwen4-35b-a3b-ud-iq4_xs-00001-of-00002.gguf":
        return "Allow about 20 GiB of extra disk space on first start for Strata’s prepared files."
    return "Strata may use extra disk space to prepare local model files."


def command(c):
    model = model_path(c)
    flags = by_flag(c["args"])
    cmd = [c["exe"], "launch", "--no-tui", "--output", "json", "--access", "local", "--no-api-key",
           "--save-preset", c["preset"], "--port", str(c["port"]), "--tune", "skip"]
    if build := c.get("catalog"):
        # Prepared models need Terminal's official build rules and companion files.
        if installed_model(build["config"]) != Path(model):
            raise ValueError("Strata’s installation changed. Add this build again from Download models.")
        cmd.extend(["--family", build["family"], "--model", build["model"]])
    else:
        cmd.extend(["--model-path", model])
        name = Path(model).name
        # Terminal 0.2.35 reads "arch" but Nano packs store "architecture".
        if nano := re.fullmatch(r"NemoChonk-Nano-95B-A7B-(Compact|Ultra)\.strata", name, re.I):
            # A custom label makes setup use this file even when both builds share a folder.
            cmd.extend(["--family", "nemochonk", "--model", nano[1].title(), "--custom-label", Path(model).stem])
        # Terminal 0.1.85 needs an explicit size to recognise Unsloth's two-shard Qwen4.
        elif qwen := QWEN4_SPLIT.fullmatch(name):
            cmd.extend(["--family", "qwen4-35b-a3b", "--model", qwen[1]])
    for key, default in (("--context", "8192"), ("--parallel", "1"), ("--vision", "off"), ("--drafting", "auto")):
        cmd.extend([key, flags.get(key, [default])[-1]])
    return cmd


class Launch:
    """Keep Terminal's JSON ownership check. It prints no progress in this mode."""
    def __init__(self):
        self.started = time.monotonic()
        self.stage = "Checking model compatibility"
        self.cancelled = False
        self.engine_download = False
        self.log = None

    def progress(self, pid):
        proc = psutil.Process(pid)
        preparing = False
        for child in proc.children(recursive=True):
            args = child.cmdline()
            if "strata_control.runtime" in args:
                self.stage = "Loading model"
                return False
            if "--no-start" in args:
                preparing = True
            if any(arg.endswith(("qwen4_split_gguf.py", "iq_pack.py")) for arg in args):
                self.stage = "Building Strata model files"
                return True
        # Ranged downloads preallocate .part and only open it while writing chunks.
        files = proc.open_files()
        updating = any(f.path.endswith("update.lock") for f in files)
        if (self.engine_download and updating) or any(f.path.endswith(".part") for f in files):
            self.stage = "Downloading Strata components"
            return True
        self.stage = "Preparing model files" if preparing else "Checking Strata engine"
        return preparing or updating

    def execute(self, cmd, timeout):
        checking = "--plan" in cmd
        if self.cancelled:
            raise InterruptedError
        if not checking:
            self.stage = "Checking Strata engine"
            self.started = time.monotonic()
            self.log = log_path("launch-" + cmd[cmd.index("--save-preset") + 1])
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              encoding="utf-8", errors="replace", start_new_session=os.name != "nt",
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0) as proc:
            while True:
                try:
                    out, err = proc.communicate(timeout=0.5)
                    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
                except subprocess.TimeoutExpired:
                    if timeout and time.monotonic() - self.started > timeout:
                        proc.kill()
                        raise TimeoutError("Strata took too long to check this model.") from None
                try:
                    interruptible = checking or self.progress(proc.pid)
                    if self.cancelled and interruptible:
                        if os.name == "nt":
                            for child in reversed(psutil.Process(proc.pid).children(recursive=True)):
                                child.terminate()
                            proc.terminate()
                        else:
                            os.killpg(proc.pid, signal.SIGINT)
                        try:
                            proc.communicate(timeout=10)
                        except subprocess.TimeoutExpired:
                            if os.name == "nt":
                                proc.kill()
                            else:
                                os.killpg(proc.pid, signal.SIGKILL)
                        raise InterruptedError
                except (psutil.Error, ProcessLookupError, FileNotFoundError, PermissionError):
                    pass


def run(cmd, timeout=None, launch=None):
    cmd = cli(*cmd)
    result = launch.execute(cmd, timeout) if launch else subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    try:
        data = json.loads(result.stdout)
    except ValueError:
        error = result.stderr.strip().splitlines()
        raise ValueError(error[-1] if error else "Strata Terminal returned no launch information. Check the executable and version.") from None
    if result.returncode or not data.get("ok") or data.get("serving") is False:
        error = data.get("error")
        message = (error.get("message") if isinstance(error, dict) else error) or data.get("message")
        if message and ("this model type is not supported" in message or "not a model size Strata knows" in message):
            if "--model-path" in cmd and Path(cmd[cmd.index("--model-path") + 1]).suffix.lower() == ".strata":
                raise ValueError("Strata could not identify this pack. Check its original filename or choose the matching build in Download models.")
            if "this model type is not supported" in message:
                raise ValueError("Strata does not support this model type. Try importing it with llama.cpp.")
            raise ValueError("Strata does not recognise this model variant. Choose a different build or try llama.cpp.")
        raise ValueError(message or "Strata could not start this model.")
    return data


def plan(c, launch=None):
    info = run([*command(c), "--plan"], timeout=60, launch=launch)["plan"]
    if launch and launch.cancelled:
        raise InterruptedError
    settings = info["settings"]
    build = c.get("catalog")
    matches = (not settings.get("model_path") and all(settings.get(k) == build[k] for k in ("family", "model"))
               if build else settings.get("model_path") == model_path(c))
    if (not matches or settings.get("port") != c["port"]
            or settings.get("access") != "local" or info.get("profile") != "launch-" + c["preset"]):
        raise ValueError("Strata selected a different model or server configuration. Launch cancelled.")
    download = info["download"]
    if launch:
        launch.engine_download = bool(download.get("engine_missing") or download.get("engine_update"))
    warnings = list(info.get("warnings") or [])
    if download.get("gb"):
        warnings.append(download["text"])
    elif download.get("engine_missing"):
        warnings.append("Strata will download the engine for your graphics card. Your model files are already here.")
    elif download.get("engine_update"):
        warnings.append("Strata will update the engine for your graphics card.")
    if warnings and info.get("model", {}).get("own_files"):
        warnings.append(preparation_note(c))
    return "\n".join(warnings)


def start(c, launch=None):
    result = run(command(c), launch=launch)
    if result.get("reused") or result["profile"] != "launch-" + c["preset"]:
        raise ValueError("Strata is already running outside Studio. Stop that server before starting this model.")
    return server_record(c, result["profile"])


def server_record(c, profile):
    state = run([c["exe"], "runtime", "status", "--profile", profile, "--json"], timeout=15)
    if state.get("state") != "ready" or state.get("api_url") != f"http://127.0.0.1:{c['port']}":
        raise ValueError(f"Check the Strata server for {profile}. It did not report the expected local address.")
    pid = state["child_pid"]
    return dict(profile=profile, instance=state["instance_id"], pid=pid, created=psutil.Process(pid).create_time(),
                at=time.time(), port=c["port"], exe=c["exe"])


def stop(record):
    run([record["exe"], "runtime", "stop", "--profile", record["profile"],
         "--if-instance-id", record["instance"], "--json"], timeout=120)
