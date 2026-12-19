"""llama.cpp profiles and executable lookup for PolyStudio."""
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from PyQt6.QtCore import QSettings, QStandardPaths

from model_files import model_key, model_path, shards

SETTINGS_KEY = "llamacpp/exe"


def profiles_dir():
    return (Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericConfigLocation))
            / "polystudio" / "llama.cpp")


def executable():
    saved = QSettings("polystrata", "manager").value(SETTINGS_KEY)
    return shutil.which(saved or "llama-server") or ""


def set_executable(path):
    QSettings("polystrata", "manager").setValue(SETTINGS_KEY, str(Path(path).absolute()))


def configs():
    out = []
    exe = executable()
    for p in sorted(profiles_dir().glob("llama-*.json")):
        try:
            c = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if (isinstance(c, dict) and c.get("runtime") == "llama.cpp" and c.get("model_name")
                and isinstance(c.get("args"), list) and model_path(c)):
            c["exe"] = exe
            c.setdefault("port", 8081)
            out.append((p, c))
    return out


def register(path, ctx=8192):
    # Keep symlinks intact. Hugging Face cache targets have no filename or shard number.
    model = Path(path).expanduser().absolute()
    if model.suffix.lower() != ".gguf":
        raise ValueError(f"Choose a GGUF model file. Selected {model}.")
    files = shards(model)
    if not files or files[0] != model:
        raise ValueError("Select the first shard of this model.")
    for f in files:
        if not f.is_file():
            raise ValueError(f"Model file not found: {f}")
    if int(ctx) <= 0:
        raise ValueError("Context size must be positive.")
    args = ["--model", str(model), "--ctx-size", str(ctx), "--gpu-layers", "auto"]
    key = model_key(model, {"args": args})
    for p, c in configs():
        if model_key(p, c) == key:
            return p

    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", model.stem).strip("-._")[:48] or "model"
    digest = hashlib.sha256(os.fsencode(model)).hexdigest()[:10]
    alias = f"{stem}-{digest}"
    cfg = {"runtime": "llama.cpp", "exe": executable(), "args": args, "model_name": alias,
           "display_name": model.stem, "port": 8081, "host": "127.0.0.1"}
    target = profiles_dir() / f"llama-{alias}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
        f.write("\n")
    return target


def updated(c, values, other):
    for key in ("--ctx-size", "--threads", "--batch-size", "--ubatch-size"):
        if key in values and (not values[key].isdecimal() or int(values[key]) < 1):
            raise ValueError(f"{key} must be a positive whole number.")
    if int(values.get("--ctx-size", 8192)) < 16:
        raise ValueError("Context size must be at least 16 tokens.")
    if int(values.get("--ubatch-size", 1)) > int(values.get("--batch-size", 2048)):
        raise ValueError("Microbatch size must not exceed the batch size.")
    layers = values.get("--gpu-layers", "auto")
    if layers not in ("auto", "all") and not layers.isdecimal():
        raise ValueError("GPU layers must be auto, all or a non-negative whole number.")
    port = int(values.get("cfg:port", 8081))
    if not 1 <= port <= 65535:
        raise ValueError("Choose a port from 1 to 65535.")
    if "--mmproj" in values and not Path(values["--mmproj"]).is_file():
        raise ValueError("Choose a local vision projector file.")
    reserved = {"--model", "-m", "--alias", "-a", "--host", "--port", "--parallel", "-np", "--log-file"}
    for token in other:
        if token.split("=")[0] in reserved:
            raise ValueError(f"PolyStudio manages {token.split('=')[0]}. Remove it from Other engine flags.")
    args = ["--model", model_path(c), "--ctx-size", values.get("--ctx-size", "8192"), "--gpu-layers", layers]
    for key in ("--threads", "--batch-size", "--ubatch-size", "--flash-attn", "--mmproj"):
        if key in values:
            args.extend([key, values[key]])
    return {**c, "args": args + other, "port": port}


def command(c):
    return [c["exe"], *c["args"], "--alias", c["model_name"], "--host", "127.0.0.1",
            "--port", str(c["port"]), "--parallel", "1"]


def health(props, c):
    if not props or props.get("model_alias") != c["model_name"]:
        return None
    return {"model": props["model_alias"], "loaded": True, "build_info": props.get("build_info"),
            "max_context": props.get("default_generation_settings", {}).get("n_ctx")}
