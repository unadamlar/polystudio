"""Local inference counters for the lifetime of a Studio server."""
import ctypes
import functools
import http.client
import json
import logging
import os
import sqlite3
import sys
import time
from bisect import bisect_left
from collections import deque
from contextlib import closing, suppress
from pathlib import Path

import psutil
from PyQt6.QtCore import QProcess, QStandardPaths

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_files import QUANT_IN_NAME, model_path  # noqa: E402

DB = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)) / "polystrata-studio/usage.db"


def start(server):
    if server.get("source") == "app" and server.get("pid") and server.get("since") and server.get("loaded"):
        # Read the profile in the child. Never put API keys on the command line.
        args = [str(Path(__file__).resolve()), str(server["pid"]), str(server["since"]),
                str(server["port"]), str(server["loaded"])]
        ok, _ = QProcess.startDetached(sys.executable, args)
        if not ok:
            logging.warning("Could not start the PolyStudio usage reader")


@functools.cache
def nvidia(index=0):
    try:
        lib = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        device = ctypes.c_void_p()
        if lib.nvmlInit_v2() == 0 and lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(device)) == 0:
            return lib, device
    except (OSError, AttributeError):
        pass


def energy(index=0):
    device = nvidia(index)
    if device:
        lib, handle = device
        read = getattr(lib, "nvmlDeviceGetTotalEnergyConsumption", None)
        value = ctypes.c_ulonglong()
        if read and read(handle, ctypes.byref(value)) == 0:
            return value.value / 1000


def energy_used(samples, windows):
    """Sum GPU counter changes over the union of active intervals."""
    if not samples or not windows:
        return None

    def nearest(t):
        i = bisect_left(samples, (t,))
        if i and (i == len(samples) or t - samples[i - 1][0] <= samples[i][0] - t):
            i -= 1
        stamp, joules = samples[i]
        return joules if abs(stamp - t) < .1 else None

    total = last = 0
    for start, end in sorted(windows):
        if end <= last:
            continue
        a, b = nearest(max(last, start)), nearest(end)
        if a is None or b is None or b < a:
            return None
        total += b - a
        last = end
    return total or None


def intervals(requests, tokens, seconds, end):
    # Strata reports completed requests newest first. llama.cpp only has cumulative timings.
    spans = []
    for r in requests:
        size = (r.get("prompt_tokens") or 0) + (r.get("output_tokens") or 0)
        if not size:
            continue
        duration = ((r.get("prompt_ms") or 0) + (r.get("decode_ms") or 0)) / 1000 or r["duration_s"]
        spans.append((r["time"], r["time"] + duration))
        tokens -= size
        if not tokens:
            return spans
        if tokens < 0:
            break
    return [(end - seconds, end)] if seconds else []


def metrics(port, config):
    llama = config.get("runtime") == "llama.cpp"
    key = config.get("api_key")
    if isinstance(key, list):
        key = key[0]
    headers = {"Authorization": f"Bearer {key.strip()}"} if key else {}
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=0.8)) as conn:
        conn.request("GET", "/metrics", headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            return
        raw = response.read()
    if not llama:
        data = json.loads(raw)
        t = data["totals"]
        counters = (t["prompt_tokens"] - t["reused"], t["reused"], t["output_tokens"],
                    (t["prompt_ms"] + t["decode_ms"]) / 1000)
        busy = data["live"]["state"] in ("reading", "generating")
        return counters, busy, data["hardware"].get("gpu_power"), data["engine"]["model"], data.get("requests", [])

    m = {}
    for line in raw.decode().splitlines():
        if line.startswith("llamacpp:"):
            name, value = line.split()[:2]
            m[name.removeprefix("llamacpp:")] = float(value)
    counters = (int(m["prompt_tokens_total"]), int(m.get("prompt_tokens_cached_total", 0)), int(m["tokens_predicted_total"]),
                m["prompt_seconds_total"] + m["tokens_predicted_seconds_total"])
    watts = None
    if device := nvidia():
        lib, handle = device
        power = ctypes.c_uint()
        if lib.nvmlDeviceGetPowerUsage(handle, ctypes.byref(power)) == 0:
            watts = power.value / 1000
    return counters, bool(m["requests_processing"]), watts, config["model_name"], []


def profile(path, config, model):
    if config.get("runtime", "PolyStrata") == "PolyStrata" and config.get("model_name") != model:
        # PolyStrata can switch weights without restarting the server.
        for other in path.parent.glob("strata-*.json"):
            with suppress(OSError, ValueError):
                candidate = json.loads(other.read_text())
                if isinstance(candidate, dict) and candidate.get("model_name") == model:
                    return candidate
        return {"model_name": model, "args": []}
    return config


def record(session, config, counters, now, watts, samples=(), requests=()):
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB, timeout=1)) as db, db:
        # Stop and the background reader can see the same counters.
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS cursors (
            session TEXT PRIMARY KEY, input INTEGER, cached INTEGER, output INTEGER, seconds REAL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS usage (
            finished REAL, runtime TEXT, model TEXT, quant TEXT, input INTEGER, cached INTEGER, output INTEGER,
            seconds REAL, joules REAL)""")
        old = db.execute("SELECT input,cached,output,seconds FROM cursors WHERE session=?", (session,)).fetchone()
        old = old or (0, 0, 0, 0)
        counters = tuple(map(max, counters, old))
        inp, cached, out, seconds = (a - b for a, b in zip(counters, old))
        tokens = inp + cached + out
        if not tokens:
            return
        windows = intervals(requests, tokens, seconds, now)
        joules = energy_used(samples, windows)
        if joules is None and watts is not None:
            joules = watts * seconds
        name = config.get("display_name") or config.get("model_name") or config["preset"]
        q = QUANT_IN_NAME.search(model_path(config) or "")
        db.execute("""INSERT INTO usage (finished,runtime,model,quant,input,cached,output,seconds,joules)
                      VALUES (?,?,?,?,?,?,?,?,?)""",
                   (now, config.get("runtime", "PolyStrata"), name, q[1] if q else "",
                    inp, cached, out, seconds, joules))
        db.execute("INSERT OR REPLACE INTO cursors (session,input,cached,output,seconds) VALUES (?,?,?,?,?)",
                   (session, *counters))


DATA_ERRORS = (sqlite3.Error, ValueError, KeyError, TypeError, IndexError, AttributeError)


def checkpoint(server):
    """Flush any counters the reader has not seen before Stop."""
    if server.get("source") != "app" or not server.get("pid") or not server.get("loaded"):
        return
    try:
        if psutil.Process(server["pid"]).create_time() != server["since"]:
            return
        path = server["loaded"]
        cfg = json.loads(path.read_text())
        now = time.time()
        if sample := metrics(server["port"], cfg):
            counters, _, watts, model, _ = sample
            record(f"{server['pid']}/{server['since']}", profile(path, cfg, model), counters, now, watts)
    except DATA_ERRORS + (OSError, http.client.HTTPException, psutil.Error):
        logging.warning("Could not read the final PolyStudio usage counters")


def monitor(pid, since, port, path):
    proc = psutil.Process(pid)
    if proc.create_time() != since:
        return
    cfg = json.loads(path.read_text())
    gpu = str(cfg.get("gpu") or 0)
    index = int(gpu) if gpu.isdecimal() else 0
    samples = deque(maxlen=72000)  # 30 minutes at 40 Hz
    interval = .2 if cfg.get("runtime") == "llama.cpp" else .5
    previous = (0, 0, 0, 0)
    power = count = 0
    while proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
        try:
            now = time.time()
            sample = metrics(port, cfg)
            if sample and proc.is_running():
                counters, busy, watts, model, requests = sample
                if busy and watts is not None:
                    power += watts
                    count += 1
                # llama.cpp reports cache hits before it reports prompt time.
                if counters != previous and (not busy or counters[0] != previous[0] or counters[2] != previous[2]):
                    # Without per-request timestamps the phase ended between consecutive polls.
                    end = now if requests else now - interval / 2
                    record(f"{pid}/{since}", profile(path, cfg, model), counters, end,
                           power / count if count else watts, samples, requests)
                    previous = counters
                    power = count = 0
                if not busy:
                    while len(samples) > 1 and samples[1][0] < now - 1:
                        samples.popleft()
        except (OSError, http.client.HTTPException):
            pass  # The server may still be loading. Counters survive a missed poll.
        except DATA_ERRORS as error:
            logging.warning("Could not record PolyStudio usage (%s)", type(error).__name__)
            time.sleep(4)
        # Sample independently of the metrics cadence, including work shorter than a poll.
        until = time.monotonic() + interval
        while time.monotonic() < until:
            value = energy(index)
            if value is None:
                time.sleep(interval)
                break
            samples.append((time.time(), value))
            time.sleep(.025)


if __name__ == "__main__":
    try:
        monitor(int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
    except psutil.NoSuchProcess:
        pass
