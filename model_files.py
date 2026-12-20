"""Identify the same GGUF files across runtimes and configurations."""
import re
from pathlib import Path


def model_path(c):
    a = [str(x) for x in c["args"]]
    flag = next((f for f in ("--model", "--native") if f in a[:-1]), None)     # strata-poly / the Strata engine
    return a[a.index(flag) + 1] if flag else None


SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def shards(model):
    """Every file of a model, from its first file (…-00001-of-00003.gguf) or a single .gguf."""
    p = Path(model)
    m = SHARD.search(p.name)
    if not m:
        return [p]
    n = int(m.group(2))
    return [p.with_name(SHARD.sub(f"-{i:05d}-of-{n:05d}.gguf", p.name)) for i in range(1, n + 1)]


def model_key(p, c):
    """Match the whole set of files, even through links. Unrecognised launch commands stay separate."""
    m = model_path(c)
    if not m:
        return p
    paths = shards(p.parent / (c.get("cwd") or "") / m)
    key = []
    for path in paths:
        try:
            st = path.stat()
            key.append((st.st_dev, st.st_ino) if st.st_ino else path.resolve())
        except OSError:
            key.append(path.absolute())
    return tuple(key)


QUANT_IN_NAME = re.compile(r"[-_.]((?:UD-)?(?:I?Q\d\w*?|BF16|F16|F32|MXFP4\w*?))(?:-\d{5}-of-\d{5})?\.gguf$", re.I)


def groups(args):
    """An argument list split into [flag, values...] groups."""
    out = []
    for a in map(str, args or []):
        if a.startswith("--") or not out:
            out.append([a])
        else:
            out[-1].append(a)
    return out


def by_flag(args):
    out = {}
    for group in groups(args):
        out.setdefault(group[0], []).extend(group)
    return out
