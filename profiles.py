"""Studio-owned profiles for standalone runtimes."""
import hashlib
import json
import os
import re
from pathlib import Path

from PyQt6.QtCore import QStandardPaths

from model_files import model_key, model_path, shards


def folder(name):
    return Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericConfigLocation)) / "polystudio" / name


def configs(directory, prefix, name, exe, port, identity):
    out = []
    for p in sorted(directory.glob(f"{prefix}-*.json")):
        try:
            c = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if (isinstance(c, dict) and c.get("runtime") == name and isinstance(c.get("args"), list)
                and model_path(c) and c.get(identity)):
            c["exe"] = exe
            c.setdefault("port", port)
            out.append((p, c))
    return out


def register(path, directory, prefix, existing, config):
    # Keep symlinks intact. Hugging Face cache targets have no filename or shard number.
    model = Path(path).expanduser().absolute()
    files = shards(model)
    if not files or files[0] != model:
        raise ValueError("Select the first shard of this model.")
    for f in files:
        if not f.is_file():
            raise ValueError(f"Model file not found: {f}")
    key = model_key(model, {"args": ["--model", str(model)]})
    for p, c in existing:
        if model_key(p, c) == key:
            return p
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", model.stem).strip("-._")[:48] or "model"
    digest = hashlib.sha256(os.fsencode(model)).hexdigest()[:10]
    alias = f"{stem}-{digest}"
    cfg = config(str(model), alias)
    cfg.update(display_name=model.stem, host="127.0.0.1")
    target = directory / f"{prefix}-{alias}.json"
    directory.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
        f.write("\n")
    return target
