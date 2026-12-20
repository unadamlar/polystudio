"""Base Strata Terminal owns its engines, launch presets and detached servers."""
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import psutil
from PyQt6.QtCore import QSettings

import profiles
from model_files import by_flag, model_path
from schema import INKLING, QWEN4, Setting

NAME = "Strata"
SETTINGS_KEY = "strata/exe"
# Terminal 0.2.35's GGUF importer checks architecture first, then the exact build.
GGUF_ARCHS = {*INKLING, *QWEN4, "qwen35moe", "hy_v4_flash", "nemochonk"}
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


def executable():
    saved = QSettings("polystrata", "manager").value(SETTINGS_KEY)
    if saved:
        return shutil.which(saved) or ""
    return shutil.which("strata") or shutil.which(str(Path.home() / ".local/bin/strata")) or ""


def available(arch):
    return (not arch or arch in GGUF_ARCHS) and bool(executable())


def version(exe):
    try:
        text = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=5,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    match = re.search(r"^strata (\S+)", text, re.MULTILINE)
    return match[1] if match else ""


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


def register(path, launch=None):
    if Path(path).suffix.lower() not in (".gguf", ".strata"):
        raise ValueError("Choose a GGUF or Strata model.")

    def config(model, alias):
        c = dict(runtime=NAME, exe=executable(), preset="polystudio-" + alias[-10:],
                 args=["--model", model, "--context", "8192"], port=8082)
        plan(c, launch)
        return c
    return profiles.register(path, profiles_dir(), "base", configs(), config)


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
           "--save-preset", c["preset"], "--port", str(c["port"]), "--tune", "skip", "--model-path", model]
    # Terminal 0.1.85 needs an explicit size to recognise Unsloth's two-shard Qwen4.
    qwen = re.fullmatch(r"Qwen4-35B-A3B-(UD-(?:IQ4_XS|IQ3_XXS|Q4_K_XL))-00001-of-00002\.gguf", Path(model).name, re.I)
    if qwen:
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
                              text=True, start_new_session=os.name != "nt",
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
    result = launch.execute(cmd, timeout) if launch else subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    try:
        data = json.loads(result.stdout)
    except ValueError:
        error = result.stderr.strip().splitlines()
        raise ValueError(error[-1] if error else "Strata Terminal returned no launch information. Check the executable and version.") from None
    if result.returncode or not data.get("ok") or data.get("serving") is False:
        error = data.get("error")
        message = (error.get("message") if isinstance(error, dict) else error) or data.get("message")
        if message and "this model type is not supported" in message:
            raise ValueError("Strata does not support this model type. Try importing it with llama.cpp.")
        if message and "not a model size Strata knows" in message:
            raise ValueError("Strata does not recognise this model variant. Choose a different build or try llama.cpp.")
        raise ValueError(message or "Strata could not start this model.")
    return data


def plan(c, launch=None):
    info = run([*command(c), "--plan"], timeout=60, launch=launch)["plan"]
    if launch and launch.cancelled:
        raise InterruptedError
    settings = info["settings"]
    if (settings.get("model_path") != model_path(c) or settings.get("port") != c["port"]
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
