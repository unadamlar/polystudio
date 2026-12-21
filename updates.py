"""Version checks and verified release downloads for Studio and its runtimes."""
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import ExitStack
from pathlib import Path

import strata
from installer import NO_WINDOW

STUDIO_REPO = "unadamlar/polystudio"
STUDIO_GIT = f"https://github.com/{STUDIO_REPO}.git"
LLAMA_REPO = "ggml-org/llama.cpp"
TESTED_LLAMA = 13512
LLAMA_TEST_SCOPE = "Linux CPU and CUDA"
TESTED_POLY = None  # Exact release tag or upstream commit after a compatibility run.


def github(repo, endpoint):
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases{endpoint}",
                                 headers={"User-Agent": "PolyStudio"})
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.load(response)


def github_retry_at(error):
    if not isinstance(error, urllib.error.HTTPError) or error.code not in (403, 429):
        return 0
    headers = error.headers or {}
    delay = headers.get("Retry-After", "")
    if delay.isdecimal():
        return time.time() + int(delay)
    if error.code == 429 or headers.get("X-RateLimit-Remaining") == "0":
        reset = headers.get("X-RateLimit-Reset", "")
        return int(reset) if reset.isdecimal() else time.time() + 60
    return 0


def git(folder, *args):
    return subprocess.run(["git", "-C", str(folder), *args], env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                          capture_output=True, check=True, timeout=45, text=True, errors="replace", **NO_WINDOW).stdout.strip()


def version(folder):
    try:
        if (folder / ".git").exists():
            return git(folder, "describe", "--tags", "--match", "v[0-9]*", "--always")
        return (folder / "VERSION").read_text().strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def verified_asset(asset):
    return bool(asset and isinstance(asset.get("size"), int) and asset["size"] > 0
                and re.fullmatch(r"sha256:[0-9a-f]{64}", asset.get("digest") or ""))


def checkout_status(checkout, ref, label):
    """Return a reason to skip the update unless HEAD can fast-forward."""
    ahead, behind = map(int, git(checkout, "rev-list", "--left-right", "--count", f"HEAD...{ref}").split())
    if not behind:
        return "Up to date"
    if ahead:
        return f"Local commits have diverged from {label}. Merge or rebase manually."


def studio_release(installed, checkout=None):
    try:
        release = github(STUDIO_REPO, "/latest")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return "No published release found", None
        raise
    tag = release["tag_name"]
    latest = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", tag)
    current = re.match(r"v?(\d+)\.(\d+)\.(\d+)(?:-|$)", installed)
    if not latest or release.get("draft") or release.get("prerelease"):
        return f"Latest release {tag}", None
    if current:
        if tuple(map(int, latest.groups())) <= tuple(map(int, current.groups())):
            return "Up to date", None
    elif not checkout or not re.fullmatch(r"[a-f0-9]+", installed):
        return f"Latest release {tag}", None
    notes = (release.get("body") or "").strip()
    if checkout:
        ref = f"refs/tags/{tag}"
        git(checkout, "fetch", "--no-tags", "--no-prune", STUDIO_GIT, f"{ref}:{ref}")
        if status := checkout_status(checkout, ref, tag):
            return status, None
        return f"Update available · {tag}", (tag, None, notes)
    machine = platform.machine().lower()
    mac = "Apple-Silicon" if machine in ("arm64", "aarch64") else "Intel"
    asset = {"darwin": f"PolyStudio-macOS-{mac}.zip", "linux": "PolyStudio-Linux.tar.gz",
             "win32": "PolyStudio-Windows-x64-Setup.exe"}.get(sys.platform)
    package = next((a for a in release["assets"] if a["name"] == asset), None)
    if not verified_asset(package):
        return f"{tag} · No verified package for this platform", None
    return f"Update available · {tag}", (tag, package, notes)


def download(repo, tag, asset, archive, progress, stopped):
    release = f"download/{tag}" if tag else "latest/download"
    url = f"https://github.com/{repo}/releases/{release}/{asset['name']}"
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as out:
        while chunk := response.read(1 << 20):
            if stopped():
                raise InterruptedError()
            out.write(chunk)
            digest.update(chunk)
            progress(out.tell(), asset["size"])
    if archive.stat().st_size != asset["size"] or "sha256:" + digest.hexdigest() != asset["digest"]:
        raise ValueError("The download did not match the release checksum.")


def strata_package(target):
    with urllib.request.urlopen(strata.FEED + "/install-manifest.txt", timeout=20) as response:
        lines = response.read(65536).decode().splitlines()
    suffix = "zip" if target.startswith("windows-") else "tar.gz"
    for line in lines:
        fields = line.split()
        if len(fields) != 5 or fields[0] != target:
            continue
        _, version, name, sha, size = fields
        if (re.fullmatch(r"\d+\.\d+\.\d+", version) and name == f"strata-control-{version}-{target}.{suffix}"
                and re.fullmatch("[0-9a-f]{64}", sha) and size.isdecimal() and int(size) > 0):
            return dict(name=name, digest="sha256:" + sha, size=int(size), version=version)
        raise ValueError("Invalid Strata release manifest.")
    raise ValueError("Strata has no Terminal download for this computer in the current release.")


def install_strata(folder, progress, stopped, *, asset=None):
    target = strata.target()
    if not target:
        raise ValueError("Strata does not support this computer.")
    asset = asset or strata_package(target)
    if stopped():
        raise InterruptedError
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        archive, files = Path(temp) / "package", Path(temp) / "files"
        download(strata.REPO, None, asset, archive, progress, stopped)
        if stopped():
            raise InterruptedError
        if target.startswith("windows-"):
            with zipfile.ZipFile(archive) as package:
                package.extractall(files)
            command = "bin/strata.cmd"
        else:
            with tarfile.open(archive) as package:
                package.extractall(files, filter="data")
            command = "bin/strata"
        exe = files / command
        if not exe.is_file() or (files / "VERSION").read_text().strip() != asset["version"]:
            raise ValueError("The package does not match the Strata release.")
        version = strata.version(exe)
        if not version:
            raise ValueError("The downloaded Strata Terminal could not start.")
        if stopped():
            raise InterruptedError
        report = strata.check(exe)
        if stopped():
            raise InterruptedError
        dest = folder / asset["version"]
        if dest.exists():
            dest = folder / (asset["version"] + "-" + Path(temp).name)
        files.rename(dest)
        return dest / command, version, report


def stage_studio(work, tag, asset, progress, stopped):
    archive = work / asset["name"]
    download(STUDIO_REPO, tag, asset, archive, progress, stopped)
    if stopped():
        raise InterruptedError()
    if sys.platform == "win32":
        return archive
    if sys.platform == "darwin":
        # Preserve the app bundle's symlinks and executable permissions.
        subprocess.run(["/usr/bin/ditto", "-x", "-k", archive, work], check=True)
        app = work / "PolyStudio.app"
        code = app / "Contents/Resources"
        python = code / "python/bin/python3.12"
        if not os.access(app / "Contents/MacOS/PolyStudio", os.X_OK):
            raise ValueError("Missing Mac launcher.")
    else:
        with tarfile.open(archive) as package:
            if any(not (m.isfile() or m.isdir()) for m in package):
                raise ValueError("Unexpected link or device in the release.")
            package.extractall(work, filter="data")
        app = code = work / "PolyStudio"
        python = sys.executable
    if version(code) != tag or not (code / "manager.py").is_file():
        raise ValueError(f"The download does not contain PolyStudio {tag}.")
    # Check imports with the interpreter that will run this release.
    subprocess.run([python, "-B", "-c", "import sys; sys.path.insert(0, '.'); import manager"],
                   cwd=code, check=True, timeout=30, capture_output=True)
    return app


def install_studio(studio, staged):
    """Replace only packaged files on Linux. Restore the old app if replacement or launch fails."""
    if sys.platform == "win32":
        # The bundled Python locks its own files. The installer waits for this process to exit.
        installer = studio.parent / "PolyStudio-Update.exe"
        staged.replace(installer)
        subprocess.Popen([installer, f"/UPDATE={os.getpid()}"], cwd=studio.parent)
        return
    if sys.platform == "darwin":
        bundle = studio.parents[1]
        if bundle.suffix != ".app" or studio != bundle / "Contents/Resources":
            raise ValueError("Cannot locate the installed PolyStudio.app.")
        files = [(staged, bundle)]
        command = [bundle / "Contents/MacOS/PolyStudio"]
    else:
        files = [(p, studio / p.relative_to(staged)) for p in staged.rglob("*") if p.is_file()]
        command = [sys.executable, studio / "manager.py"]
    with ExitStack() as rollback:
        for i, (new, old) in enumerate(files):
            if sys.platform != "darwin":
                if old.parent.resolve() != old.parent or old.is_symlink():
                    raise ValueError(f"Cannot update a linked file: {old}")
                if old.exists() and not old.is_file():
                    raise ValueError(f"Expected a file at {old}. Nothing was replaced.")
            old.parent.mkdir(parents=True, exist_ok=True)
            if old.exists():
                backup = staged.parent / f"previous-{i}"
                old.rename(backup)
                rollback.callback(backup.rename, old)
            new.rename(old)
            rollback.callback(old.rename, new)
        subprocess.Popen(command, cwd=studio, start_new_session=True)
        rollback.pop_all()


def poly_version(root):
    parts = [version(root)]
    for stamp in sorted((root / "terminal").glob("engine*/BUILD.json")):
        try:
            build = json.loads(stamp.read_text(encoding="utf-8")).get("version")
            if build and f"Engine {build}" not in parts:
                parts.append(f"Engine {build}")
        except (OSError, ValueError, AttributeError):
            pass
    return " · ".join(filter(None, parts))


def poly_status(root):
    if not (root / ".git").exists():
        return "Manual updates only", None, []
    branch = git(root, "branch", "--show-current")
    if not branch:
        # Setup follows stable PolyStrata tags for detached release checkouts.
        pattern = re.compile(r"v(\d+)\.(\d+)\.(\d+)-poly\.(\d+)")
        current = pattern.fullmatch(version(root))
        if not current:
            return "No update branch configured", None, []
        git(root, "fetch", "-q", "--tags", "origin")
        tags = git(root, "tag", "--list", "v*-poly.*").splitlines()
        latest, tag = max((tuple(map(int, m.groups())), t) for t in tags if (m := pattern.fullmatch(t)))
        if latest <= tuple(map(int, current.groups())):
            return f"{current[0]} · Up to date", None, []
        target = tag
    else:
        git(root, "fetch", "-q")
        target = git(root, "rev-parse", "@{u}")
    log = git(root, "log", "--no-show-signature", "--format=%h %s", f"HEAD..{target}")
    changes = []
    for line in log.splitlines():
        sha, _, title = line.partition(" ")
        changes.append((sha, title or "(no subject)"))
    n = len(changes)
    if not branch:
        return f"{current[0]} → {target}", target, changes
    if n:
        return f"{branch} · {n} new commit{'s' if n != 1 else ''}", target, changes
    return f"{branch} · Up to date", None, []


def llama_build(exe):
    result = subprocess.run([str(exe), "--version"], capture_output=True, timeout=12, text=True,
                            errors="replace", check=True, **NO_WINDOW)
    # Recent servers print the semantic version first. Older ones print just the build.
    match = re.search(r"^version:\s*(?:[^\n]*?\(build\s+|b?)(\d+)\b(?!\.)", result.stdout + "\n" + result.stderr, re.MULTILINE | re.IGNORECASE)
    return int(match[1]) if match and int(match[1]) else None


def llama_title(release):
    name = (release.get("name") or "").strip()
    if name and name != release["tag_name"]:
        return name
    # Numbered builds put the change title first, before commit details and download links.
    match = re.search(r"<details(?: open)?>\s*([^\s<][^\r\n]*)", release.get("body") or "")
    return match[1].strip() if match else ""


def llama_release(installed=None, exe=None):
    # /latest is a stable marker. The downloadable server builds are tagged bNNNN.
    releases = github(LLAMA_REPO, "?per_page=6")
    builds = {int(r["tag_name"][1:]): r for r in releases if re.fullmatch(r"b\d+", r["tag_name"]) and r["assets"]}
    build = max(builds)
    if build > TESTED_LLAMA > (installed or 0) and TESTED_LLAMA not in builds:
        try:
            tested = github(LLAMA_REPO, f"/tags/b{TESTED_LLAMA}")
            if tested["tag_name"] == f"b{TESTED_LLAMA}":
                builds[TESTED_LLAMA] = tested
        except (OSError, ValueError, KeyError):
            pass  # The latest nightly can still be offered.
    # GitHub publishes the tag before all platforms and GPU builds finish uploading.
    backend = llama_backend(exe)
    choices = {}
    for version in sorted(builds, reverse=True):
        if version <= (installed or 0):
            break
        if choices and version != TESTED_LLAMA:
            continue
        packages = llama_packages(version, builds[version]["assets"])
        if any(name.startswith(backend) for name in packages):
            choices[version] = packages
    titles = {v: title for v in sorted(builds, reverse=True)
              if v > (installed or 0) and (title := llama_title(builds[v]))}
    return build, dict(sorted(choices.items())), titles


def llama_packages(build, assets):
    system = {"linux": "ubuntu", "win32": "win", "darwin": "macos"}.get(sys.platform)
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine().lower())
    prefix = f"llama-b{build}-bin-{system}"
    suffix = f"-{arch}" + (".zip" if system == "win" else ".tar.gz")
    choices = {}
    packages = {a["name"]: a for a in assets if verified_asset(a)}
    for name, asset in packages.items():
        if not (name.startswith(prefix + "-") and name.endswith(suffix)):
            continue
        backend = name[len(prefix):-len(suffix)].strip("-").replace("-", " ").upper()
        backend = backend or ("Metal" if system == "macos" else "CPU")
        if "-cuda-" in name:
            companion = "cudart-" + (name.replace(f"-b{build}", "") if system == "win" else name)
            if companion in packages:
                asset = {**asset, "cudart": packages[companion]}
        choices[backend] = asset
    return choices


def llama_backend(exe):
    """Match the selected backend, including the CUDA runtime major where recorded."""
    if not exe or sys.platform == "darwin":
        return ""
    cpu = ""
    for lib in Path(exe).parent.glob("*ggml-*"):
        if "ggml-cpu" in lib.name.lower():
            cpu = "CPU"
        match = re.search(r"ggml-(cuda|vulkan|sycl|openvino|hip|opencl)", lib.name.lower())
        if not match:
            continue
        backend = match[1].upper().replace("HIP", "ROCM")
        if backend == "CUDA":
            try:
                with lib.open("rb") as f:
                    major = re.search(rb"(?:libcudart\.so\.|cudart64_)(\d+)", f.read(1 << 20))
                if major:
                    backend += " " + major[1].decode() + "."
            except OSError:
                pass
        return backend
    return cpu


def preferred_build(exe, choices):
    backend = llama_backend(exe) or "CPU"
    return next((i for i, name in enumerate(choices) if name.startswith(backend)), 0)


def install_llama(folder, build, asset, progress, stopped):
    name = asset["name"]
    if not re.fullmatch(rf"llama-b{build}-bin-[\w.-]+\.(?:tar\.gz|zip)", name):
        raise ValueError("Unexpected llama.cpp package")
    target = folder / name.removesuffix(".tar.gz").removesuffix(".zip")
    if target.exists():
        raise ValueError(f"This build is already in {target}. Choose its llama-server file.")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        archive, files = Path(temp) / name, Path(temp) / "files"
        runtime = asset.get("cudart")
        total = asset["size"] + (runtime["size"] if runtime else 0)

        def unpack(part, dest, offset):
            download(LLAMA_REPO, f"b{build}", part, archive, lambda n, _: progress(offset + n, total), stopped)
            if stopped():
                raise InterruptedError()
            if name.endswith(".zip"):
                with zipfile.ZipFile(archive) as package:
                    package.extractall(dest)
            else:
                with tarfile.open(archive) as package:
                    package.extractall(dest, filter="data")

        unpack(asset, files, 0)
        exe = next(files.rglob("llama-server.exe" if sys.platform == "win32" else "llama-server"), None)
        if not exe or not exe.is_file() or exe.is_symlink():
            raise ValueError("The package does not contain llama-server.")
        if runtime:
            libs = Path(temp) / "runtime"
            unpack(runtime, libs, asset["size"])
            for lib in libs.rglob("*"):
                if lib.name.startswith(("libcublas", "libcudart", "cublas", "cudart")) and (lib.is_symlink() or lib.is_file()):
                    lib.rename(exe.parent / lib.name)
        if llama_build(exe) != build:
            raise ValueError("The new server did not report the expected build.")
        if "-cuda-" in name or "-vulkan-" in name:
            backend = "CUDA" if "-cuda-" in name else "Vulkan"
            devices = subprocess.run([str(exe), "--list-devices"], capture_output=True, timeout=30, text=True,
                                     errors="replace", check=True, **NO_WINDOW)
            if not re.search(rf"^\s*{backend}\d+:", devices.stdout + "\n" + devices.stderr, re.MULTILINE | re.IGNORECASE):
                raise ValueError(f"No {backend} device detected. Check the driver and runtime libraries.")
        if stopped():
            raise InterruptedError()
        files.rename(target)
        return target / exe.relative_to(files)
