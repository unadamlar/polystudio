"""PolyStrata run configs, engine overrides and server command."""
import json
import re
import sys
from pathlib import Path

from installer import venv_python
from model_files import by_flag, groups
from schema import INKLING, INKLING_BELL, SECTIONS, SETUP_FLAGS

NAME = "PolyStrata"
ALL = {s.key: s for _, ss in SECTIONS for s in ss}


def command(root, path, port):
    return [str(venv_python(root)), str(root / "terminal/serve/server.py"),
            "--engine", "strata", "--config", str(path), "--port", str(port)]


def configs(term):
    out = []
    for p in sorted(term.glob("strata-*.json")):
        try:
            c = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(c, dict) and "exe" in c and "args" in c:
            out.append((p, c))
    return out


def effective_args(c):
    """Match strata_control.user_args.capture: hand edits since setup win over saved overrides."""
    user = by_flag(c.get("user_args"))
    if isinstance(c.get("args_written"), list):
        current, written = by_flag(c["args"]), by_flag(c["args_written"])
        for flag, values in current.items():
            if written.get(flag) != values:
                user[flag] = values
        for flag in written.keys() - current.keys():
            user.pop(flag, None)
    return [t for g in groups(c["args"]) if g[0] not in user for t in g] + [t for g in user.values() for t in g]


def poly(c):
    """Whether the model runs on strata-poly, the engine the settings list describes; other engines' flags are text."""
    return (c or {}).get("runtime", NAME) == NAME and Path(str((c or {}).get("exe") or "strata-poly")).name.startswith("strata-poly")


BARE_VALUES = {"--batch-mtp": "on", "--kv-block-cache": "4096"}
FLAG_ALIASES = {"--slots": "--batch", "--kv-sparse": "--basinkv", "--dflash2": "--draft-model"}
PAIRED_FLAGS = {"--loop-bf16", "--radix-prefix", "--stage-fit", "--moe-agg"} & ALL.keys()
SAMPLING_ALIASES = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
BASIN_KEYS = {key for key in ALL if key.startswith("--basinkv-")}
# The server also accepts these engine options as top-level configuration.
CONFIG_ALIASES = {k: k[2:].replace("-", "_") for k in ALL if k in BASIN_KEYS or k == "--basinkv" or k.startswith(
    ("--conversation-cache-disk-", "--conversation-cache-prefault-", "--shared-prefix-", "--conversation-cache-dir",
     "--prefill-cache-bias", "--prefill-prefetch", "--pool-uncached", "--ram-experts-mib", "--pin-dir", "--pin-cache-mib"))}


def parse_args(args, known=True):
    """(setup-written flags, {flag: value or True}, other flags) of a config's "args". known=False: no flag is one
    of the settings list's (another engine's config)."""
    setup, vals, other = [], {}, []
    for chunk in groups(args):
        key = FLAG_ALIASES.get(chunk[0], chunk[0]) if known else chunk[0]
        positive = key.replace("--no-", "--", 1)
        if known and positive in PAIRED_FLAGS:
            vals[positive] = "on" if key == positive else "off"
            continue
        if known and key == "--basinkv-paged":
            vals["--basinkv-pool-mib"] = "auto"
            continue
        if known and key == "--trace-events":
            vals["cfg:trace_events"] = "on"
            continue
        if known and key.startswith(("--batch-mtp=", "--pin-dir=", "--shared-prefix-mib=", "--shared-prefix-dir=")):
            key, mode = key.split("=", 1)
            chunk = [key, mode]
        if key in SETUP_FLAGS:
            setup += chunk
        elif known and key in ALL:
            if ALL[key].kind in ("flag", "noflag"):
                vals[key] = True
                other += chunk[1:]
            else:
                vals[key] = chunk[1] if len(chunk) > 1 else BARE_VALUES.get(key, "")
                other += chunk[2:]
        else:
            other += chunk
    return setup, vals, other


def stored_value(cfg, key, vals):
    """A setting's value as the row shows it: None (default), True (a flag), or text."""
    if key == "--radix-prefix" and poly(cfg) and isinstance(cfg.get("radix_prefix"), bool):
        return "on" if cfg["radix_prefix"] else "off"
    if key == "cfg:trace_events" and key in vals:
        return vals[key]
    if key == INKLING_BELL:
        value = (cfg.get("env") or {}).get(key[4:])
        return None if value is None else "on" if str(value) == "1" else "off"
    if key.startswith("--"):
        if key == "--batch-mtp" and poly(cfg) and key not in vals and cfg.get("batch_mtp") is True:
            return "on"
        if key == "--no-draft" and poly(cfg):
            mode = str(cfg.get("drafting")).strip().lower()
            if cfg.get("mtp") is False or mode == "off":
                return True
            if mode == "mtp":
                return None
        if key in BASIN_KEYS and cfg.get("basinkv") is not True:
            return vals.get(key)
        if key == "--batch" and key not in vals and poly(cfg):
            parallel = cfg.get("parallel")
            return str(parallel) if isinstance(parallel, int) and parallel > 1 else None
        if key == "--pin-dir" and poly(cfg):
            return cfg.get("pin_dir") or vals.get(key)
        if key == "--shared-prefix-dir" and poly(cfg) and "shared_prefix_dir" in cfg:
            return cfg["shared_prefix_dir"] or None
        name = CONFIG_ALIASES.get(key)
        if name and cfg.get(name) is not None and poly(cfg):
            override = key.startswith("--shared-prefix-") or key == "--conversation-cache-dir" or (
                key == "--conversation-cache-disk-mib" and cfg.get("conversation_cache_dir") and isinstance(cfg[name], int) and cfg[name] > 0)
            if key not in vals or override:
                if key in ("--basinkv-hot-quant", "--basinkv-pool-mib"):
                    value = str(cfg[name]).strip().lower()
                    if key == "--basinkv-hot-quant":
                        return value if value in ("fp16", "q8_0") else None
                    if value in ("none", "off"):
                        return "0"
                    return value if value == "auto" or re.fullmatch(r"[0-9]{1,12}", value) else None
                if ALL[key].kind == "flag":
                    return True if cfg[name] is True else None
                return str(cfg[name])
        return vals.get(key)
    if key.startswith("sampling:"):
        block, name = cfg.get("sampling") or {}, key.split(":", 1)[1]
        v = block.get(name)
        if v is None and name in SAMPLING_ALIASES:
            v = block.get(SAMPLING_ALIASES[name])
    else:
        v = cfg.get(key.split(":", 1)[1])
    if v is None:
        return None
    if key == "cfg:decode_quantum" and str(v).lower() in ("off", "none"):
        return "0"
    if key == "cfg:reasoning_loop_recovery" and v is True:
        return "recover"
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, list):
        return ", ".join(map(str, v))
    return str(v)


def typed(setting, text):
    """Text from a row, as the config stores it."""
    if setting.key == "cfg:reasoning_effort" and re.fullmatch(r"0(?:\.\d+)?", text):
        return float(text)
    if setting.key == "cfg:reasoning_loop_recovery" and text == "off":
        return False
    if setting.kind == "cbool":
        return text == "on"
    if setting.key == "cfg:aliases":
        return [x.strip() for x in text.split(",") if x.strip()]
    if setting.kind in ("int", "slider"):
        return int(text)
    if setting.kind == "float":
        return float(text)
    return text


def validate_settings(v, arch=None):
    slots = v.get("--gpu-resident-slots", "auto")
    if slots != "auto" and not re.fullmatch(r"[1-9]|1[0-7]", slots):
        raise ValueError("Set GPU conversations to auto or a whole number from 1 to 17.")
    cutoff = v.get("--dflash2-conf-cut", "off")
    if cutoff not in ("auto", "on", "off") and not 0 <= float(cutoff) <= 1:
        raise ValueError("Set DFlash2 confidence to auto, on, off or a number from 0 to 1.")
    pool = v.get("--basinkv-pool-mib", "off")
    if pool not in ("off", "none", "auto") and not re.fullmatch(r"[0-9]{1,12}", pool):
        raise ValueError("Set shared BasinKV memory to auto, off or a whole number of MiB.")
    if pool == "auto" or (pool.isdecimal() and int(pool)):
        if "--basinkv" not in v or (arch and arch not in ALL["--basinkv-pool-mib"].models):
            raise ValueError("Shared BasinKV memory requires BasinKV on a supported model.")
    if "--max-vram-mib" in v and not re.fullmatch(r"[0-9]+", v["--max-vram-mib"]):
        raise ValueError("Use a non-negative whole number of MiB for the model VRAM limit.")
    if int(v.get("--max-context", 8192)) < 16:
        raise ValueError("Context length must be at least 16 tokens.")
    if not 0 < float(v.get("sampling:top_p", 1)) <= 1:
        raise ValueError("Top P must be greater than 0 and at most 1.")
    for key in ("sampling:seed", "sampling:repetition_penalty"):
        if float(v.get(key, 1)) <= 0:
            raise ValueError(f"{ALL[key].label} must be positive.")
    if "--draft-vocab-file" in v and "--draft-vocab" in v:
        raise ValueError("Choose either Draft word list or Draft vocabulary. Reset the other one.")
    if "--basinkv" in v:
        if v.get("--kv", "fp16") != "fp16" or int(v.get("--kv-resident", 0)) > 0:
            raise ValueError("For BasinKV, reset the conversation memory format and GPU token limit to their defaults.")
        resident = int(v.get("--basinkv-resident", 2048))
        if resident < 256 or resident % 256:
            raise ValueError("BasinKV needs at least 256 tokens on the GPU, in multiples of 256.")
        if arch in INKLING and "--draft-model" in v:
            raise ValueError("Inkling 2 cannot use an external drafter with BasinKV. Clear External drafter first.")
        if arch == "nemochonk" and (v.get("--basinkv-hot-quant", "fp16") != "fp16" or "--basinkv-qsa" in v):
            raise ValueError("Nano requires fp16 GPU storage with BasinKV. Reset the GPU format and turn off QSA.")
    elif v.get("--basinkv-hot-quant", "fp16") != "fp16" or "--basinkv-qsa" in v:
        raise ValueError("Enable BasinKV before changing its GPU format or using the QSA index.")
    if "--kv-block-cache" in v:
        if sys.platform == "darwin" and v.get("--kv", "fp16") not in ("fp16", "q8_0", "nvfp4"):
            raise ValueError("The Metal block cache requires fp16, q8_0 or nvfp4.")
        blocks = int(v["--kv-block-cache"])
        if not 1024 <= blocks <= 1048576 or blocks % 32:
            raise ValueError("Use 1024 to 1048576 GPU cache blocks, in multiples of 32.")
        if "--basinkv" in v or int(v.get("--kv-resident", 0)) > 0:
            raise ValueError("Turn off BasinKV and reset the GPU token limit before using the block cache.")
    elif "--kv-block-stage-above" in v:
        raise ValueError("Set the GPU cache size in blocks first.")
    if "--shared-prefix-dir" in v and int(v.get("--shared-prefix-mib", 0)) <= 0:
        raise ValueError("Set a positive shared prompt cache size before choosing a folder.")
    ram = v.get("--conversation-cache-mib", "0")
    if ram != "auto" and (not ram.isdecimal() or int(ram) > 1 << 24):
        raise ValueError("Set parked conversations RAM to auto or a whole number from 0 to 16777216 MiB.")
    if "--conversation-cache-dir" in v:
        if ram != "auto" and int(ram) == 0:
            raise ValueError("Set parked conversations RAM to auto or a positive size before choosing an overflow folder.")
    elif "--conversation-cache-disk-dir" not in v and int(v.get("--conversation-cache-disk-mib", 0)) > 0:
        raise ValueError("Choose a chat cache folder before setting a disk budget.")
    if float(v.get("--basinkv-alpha", -1)) > 1:
        raise ValueError("BasinKV Quest radius weight must be at most 1. Negative values select automatic mode.")
    for key in ("sampling:temperature", "sampling:top_k", "sampling:presence_penalty", "sampling:frequency_penalty",
                "sampling:penalty_last_n", "--basinkv-beta", "--prompt-cache", "--prompt-cache-every",
                "--conversation-cache-min-tokens", "--conversation-cache-min-free-mib",
                "--conversation-cache-disk-mib", "--conversation-cache-disk-queue-mib",
                "--conversation-cache-disk-min-tokens", "--conversation-cache-prefault-mib",
                "--shared-prefix-mib", "--kv-block-stage-above", "--draw-temp", "cfg:min_answer_tokens"):
        if float(v.get(key, 0)) < 0:
            raise ValueError(f"{ALL[key].label} must be zero or more.")
    if "--conversation-cache-dir" in v and int(v.get("--conversation-cache-disk-mib", 1)) <= 0:
        raise ValueError("Use a positive disk budget for the overflow folder.")
    if float(v.get("--consensus-bias", 0)) > 0 and int(v.get("--cache-bias-from-rank", 0)) < 1:
        raise ValueError("Protect at least one top expert before preferring experts shared by requests.")
    for key, low, high in (("cfg:port", 1, 65535), ("--batch", 0, 15 if arch in INKLING else 16), ("--prompt-batch", 1, 4096),
                           ("--window", 0, 8), ("--expert-swaps", -1, 256), ("sampling:min_p", 0, 1),
                           ("--basinkv-cap", 1, 64), ("--conversation-cache-slots", 0, 1024),
                           ("--batch-mtp-max-seqs", 1, 16), ("--batch-mtp-min-hit", 0, 1),
                           ("--draft-cache-boost", 1, 16), ("--prefill-cache-bias", 0, 16),
                           ("--park-checkpoints", 2, 64), ("--prefill-cache-bias-max", 32, 1048576),
                           ("--max-vram-mib", 0, 2147483647), ("--radix-fork-min", 1, 16777216),
                           ("cfg:decode_quantum", 8, 4096)):
        if key in v and not low <= float(v[key]) <= high:
            zero = key in ("--park-checkpoints", "--prefill-cache-bias-max", "cfg:decode_quantum")
            if not zero or int(v[key]) != 0:
                raise ValueError(f"{ALL[key].label} must be {'0 or ' if zero else ''}{low} to {high}.")
    cap = v.get("cfg:max_active_decode", "off").lower()
    if cap not in ("auto", "off", "none") and not (cap.isdecimal() and 0 <= int(cap) <= 1024):
        raise ValueError("Simultaneous writers accepts auto, off or 0 to 1024.")
    if int(v.get("cfg:thinking_max_codeblocks", 0)) < 0:
        raise ValueError("The thinking code block limit must be zero or more.")


def settings(c):
    _, vals, other = parse_args(effective_args(c), poly(c))
    return {key: stored_value(c, key, vals) for key in ALL}, other


def updated(c, values, other, original, arch):
    c = json.loads(json.dumps(c))
    vals = {k: v for k, v in values.items() if v is not None}
    validate_settings(vals, arch)
    setup, flags, _ = parse_args(effective_args(c), poly(c))
    args, sampling = list(setup), dict(c.get("sampling") or {})
    basin_config = c.get("basinkv") is True
    for key, setting in ALL.items():
        v = values[key]
        if key == INKLING_BELL:
            if v != original[key]:
                if v is None:
                    c["env"].pop(key[4:], None)
                    if not c["env"]:
                        del c["env"]
                else:
                    c.setdefault("env", {})[key[4:]] = "1" if v == "on" else "0"
            continue
        if key in PAIRED_FLAGS:
            if key == "--radix-prefix" and poly(c) and "radix_prefix" in c:
                if v is None:
                    c.pop("radix_prefix")
                else:
                    c["radix_prefix"] = v == "on"
            elif v is not None:
                args.append(key if v == "on" else "--no-" + key[2:])
            continue
        if key == "cfg:trace_events" and key in flags and v == "on":
            args.append("--trace-events")
            continue
        if key == "--no-draft" and poly(c):
            if v == original[key]:
                v = flags.get(key)
            elif not v:
                c.pop("mtp", None)
                if str(c.get("drafting")).strip().lower() == "off":
                    c.pop("drafting")
            elif str(c.get("drafting")).strip().lower() == "mtp":
                c.pop("drafting")
        if key == "--batch-mtp" and poly(c) and c.get("batch_mtp") is True:
            if v != original[key]:
                c.pop("batch_mtp")
            elif key not in flags:
                continue
        if key == "--batch" and poly(c) and "parallel" in c and key not in flags:
            if v != original[key]:
                c["parallel"] = max(1, int(v or 1))
            continue
        if key.startswith("--"):
            name = CONFIG_ALIASES.get(key)
            if key in BASIN_KEYS and not basin_config:
                name = None
            # A directory supplied by the server arrives after the engine validates command-line budgets.
            use_config = name in c
            if key == "--conversation-cache-disk-mib":
                if values["--conversation-cache-dir"] and not c.get("conversation_cache_dir"):
                    use_config = False
                    if poly(c):
                        c.pop(name, None)
                elif c.get("conversation_cache_disk_dir"):
                    use_config = True
            if use_config and poly(c):
                if v is None:
                    if c.get(name) is not False:
                        c.pop(name, None)
                else:
                    c[name] = typed(setting, v)
            elif v is True or (key in BARE_VALUES and v == BARE_VALUES[key]):
                args.append(key)
            elif v is not None:
                args += [key, v]
            continue
        name = key.split(":", 1)[1]
        target = sampling if key.startswith("sampling:") else c
        if target is sampling and name in SAMPLING_ALIASES:
            sampling.pop(SAMPLING_ALIASES[name], None)
        if v is None:
            target.pop(name, None)
        else:
            target[name] = typed(setting, v)
    c["args"] = args + other
    # PolyStrata applies "user_args" over "args" at every start, and setup moves hand edits there: keep it equal to
    # what differs from setup's last write, so it never overrides what was saved here
    written = c.get("args_written")
    if isinstance(written, list):
        was = by_flag(written)
        user = [t for k, g in by_flag(c["args"]).items() if was.get(k) != g for t in g]
    else:
        user = []
    if user:
        c["user_args"] = user
    else:
        c.pop("user_args", None)
    if sampling:
        c["sampling"] = sampling
    else:
        c.pop("sampling", None)
    return c
