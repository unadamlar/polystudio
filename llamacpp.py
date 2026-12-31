"""llama.cpp profiles and executable lookup for PolyStudio."""
import re
import shutil
from pathlib import Path

from PyQt6.QtCore import QSettings

import profiles
from model_files import groups, model_path
from schema import LLAMA_SECTIONS as SECTIONS

NAME = "llama.cpp"
ALL = {s.key: s for _, ss in SECTIONS for s in ss}
SETTINGS_KEY = "llamacpp/exe"


def profiles_dir():
    return profiles.folder(NAME)


def executable():
    saved = QSettings("polystrata", "manager").value(SETTINGS_KEY)
    return shutil.which(saved or "llama-server") or ""


def tokenizer():
    if exe := executable():
        tool = Path(exe).resolve().with_name("llama-tokenize" + (".exe" if exe.lower().endswith(".exe") else ""))
        if tool.is_file():
            return tool


def set_executable(path):
    QSettings("polystrata", "manager").setValue(SETTINGS_KEY, str(Path(path).absolute()))


def configs():
    return profiles.configs(profiles_dir(), "llama", NAME, executable(), 8081, "model_name")


def register(path, ctx=8192):
    if Path(path).suffix.lower() != ".gguf":
        raise ValueError(f"Choose a GGUF model file. Selected {path}.")
    if int(ctx) <= 0:
        raise ValueError("Context size must be positive.")

    def config(model, alias):
        args = ["--model", model, "--ctx-size", str(ctx), "--gpu-layers", "auto"]
        return dict(runtime=NAME, exe=executable(), args=args, model_name=alias, port=8081)
    return profiles.register(path, profiles_dir(), "llama", configs(), config)


def parse_llama_args(args):
    vals, other = {}, []
    aliases = {"-ngl": "--gpu-layers", "--n-gpu-layers": "--gpu-layers",
               "--model-draft": "--spec-draft-model", "-md": "--spec-draft-model",
               "-ngld": "--spec-draft-ngl", "--gpu-layers-draft": "--spec-draft-ngl",
               "--n-gpu-layers-draft": "--spec-draft-ngl", "-fitt": "--fit-target"}
    for chunk in groups([aliases.get(arg, arg) for arg in args]):
        key = chunk[0]
        if key == "--model":
            continue
        if key in ALL and len(chunk) > 1:
            vals[key] = chunk[1]
            other.extend(chunk[2:])
        else:
            other.extend(chunk)
    return vals, other


def settings(c):
    values, other = parse_llama_args(c["args"])
    values["cfg:port"] = str(c["port"])
    return {k: v for k, v in values.items() if v != ALL[k].default.removesuffix(" tokens")}, other


def updated(c, values, other):
    for key in ("--ctx-size", "--threads", "--batch-size", "--ubatch-size", "--spec-draft-n-max"):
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
    if "--fit-target" in values and not re.fullmatch(r"[0-9]+(,[0-9]+)*", values["--fit-target"]):
        raise ValueError("Enter free GPU memory in MiB, separated by commas for multiple GPUs.")
    if values.get("--spec-type") in ("draft-dflash", "draft-dflash2"):
        draft = Path(values.get("--spec-draft-model", ""))
        if not (draft if draft.is_absolute() else profiles_dir() / draft).is_file():
            raise ValueError("Choose a local DFlash GGUF or clear the draft method.")
    ngl = values.get("--spec-draft-ngl", "auto")
    if ngl not in ("auto", "all") and not ngl.isdecimal():
        raise ValueError("Draft GPU layers must be auto, all or a non-negative whole number.")
    reserved = {"--model", "-m", "--alias", "-a", "--host", "--port", "--parallel", "-np", "--log-file"}
    for token in other:
        if token.split("=")[0] in reserved:
            raise ValueError(f"PolyStudio manages {token.split('=')[0]}. Remove it from Other engine flags.")
    args = ["--model", model_path(c), "--ctx-size", values.get("--ctx-size", "8192"), "--gpu-layers", layers]
    for key in ("--threads", "--batch-size", "--ubatch-size", "--flash-attn", "--mmproj",
                "--fit-target", "--spec-type", "--spec-draft-model", "--spec-draft-n-max", "--spec-draft-ngl"):
        if key in values:
            args.extend([key, values[key]])
    return {**c, "args": args + other, "port": port}


def command(c):
    args = list(c["args"])
    flags = dict(zip(args, args[1:]))
    # llama.cpp b13523 fits the main model without counting DFlash. Its compute buffers use the GPU even with its
    # weights on the CPU.
    if (flags.get("--spec-type") in ("draft-dflash", "draft-dflash2")
            and flags.get("--gpu-layers", "auto") == "auto"):
        draft = profiles_dir() / flags.get("--spec-draft-model", "")
        margin = flags.get("--fit-target", "1024")
        if draft.is_file() and margin.isdecimal():
            weights = 0 if flags.get("--spec-draft-ngl") == "0" else draft.stat().st_size
            reserve = (weights + (1 << 20) - 1) // (1 << 20) + 256
            if "--fit-target" not in args:
                args.extend(["--fit-target", margin])
            args[args.index("--fit-target") + 1] = str(int(margin) + reserve)
    return [c["exe"], *args, "--alias", c["model_name"], "--host", "127.0.0.1",
            "--port", str(c["port"]), "--parallel", "1"]


def health(props, c):
    if not props or props.get("model_alias") != c["model_name"]:
        return None
    return {"model": props["model_alias"], "loaded": True, "build_info": props.get("build_info"),
            "images": (props.get("modalities") or {}).get("vision"),
            "max_context": props.get("default_generation_settings", {}).get("n_ctx")}
