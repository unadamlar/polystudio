"""Offscreen tests in a sandbox install: they never start, stop or edit the real model (unit polystrata-test).
Run: python3 -m unittest test_studio"""
import hashlib
import io
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
SANDBOX = Path(tempfile.mkdtemp(prefix="studio-test-"))
ROOT = SANDBOX / "PolyStrata"
(ROOT / "terminal" / "serve").mkdir(parents=True)
(ROOT / "terminal" / "serve" / "server.py").touch()
(ROOT / "terminal" / "strata-poly").touch()            # files the model needs, or Start refuses it
(SANDBOX / "m.gguf").touch()
(ROOT / "terminal" / "strata-test.json").write_text(json.dumps({
    "exe": str(ROOT / "terminal" / "strata-poly"), "args": ["--model", str(SANDBOX / "m.gguf")],
    "args_written": ["--model", str(SANDBOX / "m.gguf")], "model_name": "test", "port": 19999}))
os.environ.update(POLYSTRATA_UNIT="polystrata-test", POLYSTRATA_DIR=str(ROOT), XDG_CONFIG_HOME=str(SANDBOX / "xdg"),
                  XDG_CACHE_HOME=str(SANDBOX / "cache"), QT_QPA_PLATFORM="offscreen")
sys.path.insert(0, str(HERE))

from PyQt6.QtCore import QPoint, QPointF, Qt, QTimer  # noqa: E402
from PyQt6.QtGui import QContextMenuEvent, QImage, QWheelEvent  # noqa: E402
from PyQt6.QtTest import QSignalSpy, QTest  # noqa: E402
from PyQt6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QLineEdit,
    QListWidgetItem,
    QMenu,
    QMessageBox,
)

app = QApplication.instance() or QApplication([])
import connections as C  # noqa: E402
import image_catalog
import image_engine as images  # noqa: E402
import image_setup  # noqa: E402
import installer as I  # noqa: E402
import llamacpp  # noqa: E402
import manager as M  # noqa: E402
from image_page import Comparison, combinations, result_settings
from image_tools import Canvas, MaskDialog, blank, composite, extend, png

assert M.UNIT == "polystrata-test" and M.ROOT == ROOT
Yes, No, Save = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No, QMessageBox.StandardButton.Save
real_run = subprocess.run


class ImageRecipes(unittest.TestCase):
    def test_find_comfy_in_renamed_folder_and_preserve_venv_path(self):
        root = SANDBOX / "image-setup"
        folder = root / "renamed" / "engine"
        (folder / "comfy").mkdir(parents=True)
        (root / "main.py").touch()
        (folder / "main.py").touch()
        (folder / "folder_paths.py").touch()
        python = folder / ".venv" / image_setup.PYTHON
        python.parent.mkdir(parents=True)
        python.touch()
        self.assertEqual(image_setup.find_comfy([root], mock.Mock(), lambda: False), [folder])
        self.assertEqual(image_setup.python_for(folder), str(python))
        with self.assertRaises(FileExistsError):
            image_setup.install_comfy(folder, mock.Mock(), lambda: False)
        self.assertTrue(python.exists())

    def test_bf16_changes_weights_and_keeps_model_specific_workflow(self):
        for key in ("fibo", "edit", "ming", "turbo", "qwen"):
            base = images.workflow(key, "Boat", 704, 640, 42, "input.png")
            variant = images.workflow(key + "_bf16", "Boat", 704, 640, 42, "input.png")
            weights = variant["model"]["inputs"]["unet_name"]
            self.assertTrue(weights.endswith("_bf16.safetensors"))
            base["model"]["inputs"]["unet_name"] = weights
            self.assertEqual(base, variant)

    def test_mask_paints_a_point_and_preserves_every_other_pixel(self):
        image = QImage(64, 32, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.red)
        result = blank(image.size())
        c = Canvas(image, QImage())
        c.diameter = 10
        c.last = QPointF(20, 20)
        c.stroke(c.last)
        edited = composite(image, result, c.mask)
        self.assertEqual(edited.pixel(20, 20), result.pixel(20, 20))
        self.assertEqual(edited.pixel(32, 20), image.pixel(32, 20))
        c.mode = "Erase"
        c.stroke(c.last)
        self.assertEqual(c.mask, result)
        framed, mask = extend(image, 82, 32)
        edited = composite(framed, blank(framed.size()), mask)
        self.assertEqual(edited.copy(9, 0, 64, 32), image)
        self.assertEqual(edited.pixel(8, 0), result.pixel(0, 0))
        _, sampling = extend(image, 82, 32, sampling=True)
        self.assertEqual(sampling.pixel(9, 0), mask.pixel(8, 0))
        self.assertEqual(sampling.pixel(41, 0), mask.pixel(41, 0))

    def test_edit_graph_conditions_on_extra_images_and_masks_source_latents(self):
        for key in ("flux", "edit", "fibo", "qwen", "ming"):
            graph = images.workflow(key, "Boat", 704, 640, 42, "input.png", references=["style.png"],
                                    mask="mask.png", denoise=.4)
            node, slot = ("condition", "images.image1") if key == "flux" else ("text", "images.image_2")
            self.assertEqual(graph[node]["inputs"][slot], ["ref0", 0])
            self.assertEqual(graph["sample"]["inputs"]["denoise"], .4)
            self.assertEqual(graph["sample"]["inputs"]["latent_image"], ["masked", 0])
            self.assertEqual(graph["masked"]["inputs"]["samples"], ["encode", 0])
        graph = images.workflow("qwen", "Boat", 704, 640, 42, "in.png", control=.8)
        self.assertEqual(graph["control"]["inputs"]["image"], ["edges", 0])
        self.assertEqual(graph["sample"]["inputs"]["model"], ["control", 0])
        with self.assertRaises(ValueError):
            images.workflow("turbo", "Boat", 704, 640, 42, "in.png", denoise=.5)
        with self.assertRaises(ValueError):
            images.workflow("flux", "Boat", 704, 640, 42, "in.png", control=.8)

    def test_forceedit_blends_both_conditions_and_commits_the_decoded_image(self):
        for key, name in images.FORCEEDIT.items():
            args = (key, "Green doors", 640, 384, 42, "input.png")
            self.assertNotIn("anchor", images.workflow(*args, lora=name))
            graph = images.workflow(*args, lora=name, anchor_source="before", anchor_target="after")
            self.assertEqual(graph["anchor"]["inputs"]["source"], "before")
            sample = graph["sample"]["inputs"]
            self.assertEqual([sample[k] for k in ("positive", "negative", "sampler")],
                             [["anchor", i] for i in range(3)])
            self.assertEqual(sample["noise_seed"], 42)
            self.assertEqual(graph["commit"]["inputs"]["image"], ["decode", 0])
            self.assertEqual(graph["save"]["inputs"]["images"], ["commit", 0])
            with self.assertRaises(ValueError):
                images.workflow(*args, lora="other.safetensors", anchor_target="after")
            with self.assertRaises(ValueError):
                images.workflow(*args, lora=name, steps=1, anchor_target="after")

    def test_lora_changes_only_the_denoiser_and_negative_prompt_needs_guidance(self):
        graph = images.workflow("flux", "Boat", 704, 640, 42, cfg=2, negative="text",
                                lora="style.safetensors", strength=.7)
        self.assertEqual(graph["sample"]["inputs"]["model"], ["lora", 0])
        self.assertEqual(graph["lora"]["inputs"], {"model": ["model", 0], "strength_model": .7,
                                                  "lora_name": os.path.join("flux", "style.safetensors")})
        self.assertEqual(graph["negative"]["inputs"]["text"], "text")
        for key in ("qwen", "fibo"):
            graph = images.workflow(key, "Boat", 704, 640, 42, cfg=2, negative="text")
            self.assertEqual(graph["text"]["inputs"]["negative_prompt"], "text")
        with self.assertRaises(ValueError):
            images.workflow("flux", "Boat", 704, 640, 42, negative="text")
        with self.assertRaises(ValueError):
            images.workflow("flux", "Boat", 704, 640, 42, lora="../style.safetensors")

    def test_tuning_reaches_sampler_and_respects_fixed_schedule(self):
        graph = images.workflow("fibo", "Boat", 704, 640, 42, steps=13, cfg=3.5)
        sample = graph["sample"]["inputs"]
        self.assertEqual((sample["steps"], sample["cfg"]), (13, 3.5))
        with self.assertRaisesRegex(ValueError, "fixed"):
            images.workflow("turbo", "Boat", 704, 640, 42, steps=13)
        turbo = images.workflow("turbo", "Boat", 704, 640, 42, steps=8, cfg=1.5)
        self.assertEqual(turbo["sample"]["inputs"]["cfg"], 1.5)
        self.assertEqual(len(turbo["schedule"]["inputs"]["sigmas"].split(",")), 9)

    def test_reference_and_prompt_reach_every_sampler(self):
        for key in images.MODELS:
            with self.subTest(key=key):
                graph = images.workflow(key, "Turn it green", 1280, 800, 42, "input.png")
                sample = graph["sample"]["inputs"]
                self.assertEqual(sample.get("seed", sample.get("noise_seed")), 42)
                self.assertIn("Turn it green", graph["text"]["inputs"].values())
                seen = set()

                def visit(name, seen=seen, graph=graph):
                    if name not in seen:
                        seen.add(name)
                        for value in graph[name]["inputs"].values():
                            if isinstance(value, list):
                                visit(value[0])

                visit("save")
                self.assertTrue({"model", "clip", "vae", "text", "sample", "source"} <= seen)
                self.assertEqual(graph["source"]["inputs"]["image"], "input.png")

    def test_text_only_does_not_send_a_dummy_reference(self):
        for key in images.MODELS.keys() - {"edit", "edit_bf16"}:
            self.assertNotIn("source", images.workflow(key, "A boat", 1024, 1024, 0))
        for key in ("edit", "edit_bf16"):
            with self.assertRaises(ValueError):
                images.workflow(key, "A boat", 1024, 1024, 0)

    def test_model_requires_its_exact_local_encoder_and_decoder(self):
        folder = SANDBOX / "image-files"
        install = images.Installation(folder, folder, folder)
        net, clip, vae = images.MODELS["ming"].files()
        for name in (net, vae):
            (folder / name).parent.mkdir(parents=True)
            (folder / name).touch()
        with mock.patch.dict(images.FILES, {Path(n).stem: (None, 0) for n in (net, vae)}):
            self.assertEqual(install.missing("ming"), [clip])

    def test_image_download_resumes_checks_and_keeps_existing_files(self):
        folder = SANDBOX / "image-download"
        name = images.MODELS["flux"].files()[0]
        dest = folder / name
        dest.parent.mkdir(parents=True)
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(b"abc")
        spec = (images.FLUX, 6, hashlib.sha256(b"abcdef").hexdigest())
        response = io.BytesIO(b"def")
        response.status = 206
        with mock.patch.dict(images.FILES, {dest.stem: spec}), mock.patch.object(
                urllib.request, "urlopen", return_value=response) as get:
            image_catalog.fetch(folder, [name], mock.Mock(), lambda: False)
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")
            self.assertEqual(dest.read_bytes(), b"abcdef")
            with self.assertRaises(FileExistsError):
                image_catalog.fetch(folder, [name], mock.Mock(), lambda: False)
            image_catalog.verify(folder, [name], mock.Mock(), lambda: False)
            dest.write_bytes(b"fedcba")
            with self.assertRaisesRegex(ValueError, "does not match"):
                image_catalog.verify(folder, [name], mock.Mock(), lambda: False)
            self.assertEqual(dest.read_bytes(), b"fedcba")
            get.assert_called_once()
            dest.unlink()
            part.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "checksum"):
                image_catalog.fetch(folder, [name], mock.Mock(), lambda: False)
            self.assertFalse(dest.exists() or part.exists())

    def test_only_share_an_offline_loopback_engine_from_the_configured_install(self):
        engine = images.Engine()
        install = images.Installation(ROOT, ROOT, ROOT)
        args = [str(ROOT / "main.py"), "--listen", "127.0.0.1", "--offline"]
        with mock.patch.object(engine, "request", return_value={"system": {"argv": args}}):
            engine.start(install, None, 8188)
            self.assertTrue(engine.shared)
            for index, value in ((0, "another.py"), (2, "0.0.0.0"), (3, "--other")):
                original = args[index]
                args[index] = value
                with self.assertRaises(RuntimeError):
                    engine.start(install, None, 8188)
                args[index] = original

    def test_cancel_only_the_submitted_job(self):
        engine = images.Engine()
        engine.shared = True
        engine.client = "studio"
        engine.request = mock.Mock(side_effect=[{"prompt_id": "mine"}, {"cancelled": True}])
        cancelled = mock.Mock()
        cancelled.wait.return_value = True
        with self.assertRaises(InterruptedError):
            engine.render("flux", "A boat", 1024, 1024, 10, None, cancelled)
        engine.request.assert_called_with("/api/jobs/mine/cancel", {})


class ConnectionsTest(unittest.TestCase):
    def test_registration_preserves_existing_configs_and_undo_checks_for_edits(self):
        examples = {
            "OpenCode": '{\r\n // keep\r\n "model":"current", "providers":{/* keep */"other":{"url":"http://x"},},\r\n}',
            "Hermes": "# keep\nmodel:\n  default: current\nproviders:\n  other: {name: Existing}  # note\n",
        }
        for app, text in examples.items():
            with self.subTest(app=app), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config"
                path.write_bytes(text.encode())
                name, entry = C.provider(app, 8181, "actual", True, True)
                change = C.register(path, app, name, entry)
                self.assertEqual(next(path.parent.glob("*.bak")).read_bytes(), text.encode())
                saved = path.read_bytes()
                for part in (b"keep", b"current", b"other", b"POLYSTUDIO_8181_API_KEY", b"127.0.0.1:8181/v1"):
                    self.assertIn(part, saved)
                self.assertIsNone(C.register(path, app, name, entry))
                with self.assertRaises(ValueError):
                    C.register(path, app, name, {"name": "another provider"})
                path.write_bytes(saved + b"\n")
                with self.assertRaises(ValueError):
                    C.replace(path, *change)
                self.assertEqual(path.read_bytes(), saved + b"\n")
                path.write_bytes(saved)
                C.replace(path, *change)
                self.assertEqual(path.read_bytes(), text.encode())

    def test_missing_and_invalid_configs(self):
        for app, invalid in [("OpenCode", '{"providers": {}, "providers": {}}'), ("Hermes", "providers: [")]:
            with self.subTest(app=app), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "app/config"
                args = C.provider(app, 12345, "active", False, False)
                change = C.register(path, app, *args)
                self.assertIn("active", path.read_text())
                C.replace(path, *change)
                self.assertFalse(path.exists())
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    C.register(path, app, *args)
                self.assertEqual(path.read_text(), invalid)

    def test_tool_check_requires_a_real_tool_call(self):
        server = {"health": {"model": "active"}}
        chat = {"choices": [{"message": {"content": "OK"}}]}
        call = {"function": {"name": "ping", "arguments": "{}"}}
        tool = {"choices": [{"message": {"tool_calls": [call]}}]}
        with mock.patch.object(C, "request", side_effect=[chat, chat, chat, tool, TimeoutError()]):
            self.assertIn("tool call failed", C.check_model(server))
            self.assertIn("tool call worked", C.check_model(server))
            self.assertIn("timed out", C.check_model(server))
        limited = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
        with mock.patch.object(C, "request", side_effect=[limited, tool]):
            result = C.check_model(server)
            self.assertIn("token limit", result)
            self.assertIn("tool call worked", result)


class UsageTest(unittest.TestCase):
    def test_counts_cancelled_work_and_ignores_duplicate_or_stale_samples(self):
        path = SANDBOX / "usage.db"
        cfg = {"model_name": "demo", "args": ["--model", "demo-IQ3_M.gguf"]}
        req = dict(time=2, prompt_tokens=50, output_tokens=5, decode_ms=2000, finish="cancel")
        with mock.patch.object(M.usage, "DB", path):
            M.usage.record("one", cfg, (10, 4, 3, 1), 1, 25)
            M.usage.record("one", cfg, (10, 4, 3, 1), 2, 25)
            M.usage.record("one", cfg, (60, 4, 8, 3), 4.5, 50, [(2, 120), (4, 280)], [req])
            M.usage.record("one", cfg, (30, 4, 5, 2), 3, 50)
            M.usage.record("one", cfg, (65, 8, 9, 4), 5, 35)
            M.usage.record("two", cfg, (2, 0, 1, 1), 6, None)
        db = sqlite3.connect(path)
        self.addCleanup(db.close)
        self.assertEqual(db.execute("SELECT input,cached,output,joules,quant FROM usage").fetchall(),
                         [(10, 4, 3, 25, "IQ3_M"), (50, 0, 5, 160, "IQ3_M"),
                          (5, 4, 1, 35, "IQ3_M"), (2, 0, 1, None, "IQ3_M")])

    def test_board_energy_skips_idle_time_and_does_not_double_count_overlaps(self):
        readings = [(1, 10), (2, 20), (3, 70), (4, 120), (7, 150), (8, 240)]
        self.assertEqual(M.usage.energy_used(readings, [(7, 8), (1, 3), (2, 4)]), 200)
        self.assertIsNone(M.usage.energy_used(readings, [(0, 3)]))
        self.assertIsNone(M.usage.energy_used([(1, 60), (2, 5)], [(1, 2)]))

    def test_missed_checkpoint_cannot_hide_later_usage(self):
        path = SANDBOX / "missed.db"
        profile = ROOT / "terminal/strata-test.json"
        server = dict(source="app", pid=os.getpid(), since=M.since(os.getpid()), loaded=profile, port=19999)
        samples = [((10, 0, 0, 1), False, 50, "test", []), TimeoutError(),
                   ((260, 0, 0, 4), False, 50, "test", [])]
        with mock.patch.object(M.usage, "DB", path), mock.patch.object(M.usage, "metrics", side_effect=samples):
            M.usage.checkpoint(server)
            with self.assertLogs(level="WARNING"):
                M.usage.checkpoint(server)
            M.usage.checkpoint(server)
        db = sqlite3.connect(path)
        self.addCleanup(db.close)
        self.assertEqual(db.execute("SELECT SUM(input) FROM usage").fetchone(), (260,))

    def test_energy_covers_only_the_boards_the_server_uses(self):
        lib, cards = mock.Mock(spec=["nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetTotalEnergyConsumption"]), [0, 1, 2]
        pids = {0: 1, 1: os.getpid(), 2: os.getpid()}

        def running(device, count, infos):
            infos[0].pid, count._obj.value = pids[device], 1
            return 0

        def joules(device, value):
            value._obj.value = 1000 * (device + 1)
            return 0

        lib.nvmlDeviceGetComputeRunningProcesses_v3 = running
        lib.nvmlDeviceGetTotalEnergyConsumption = joules
        with mock.patch.object(M.usage, "nvidia", return_value=(lib, cards)):
            self.assertEqual(M.usage.boards(os.getpid()), [1, 2])
            self.assertEqual(M.usage.energy([1, 2]), 5)
            pids.update({1: 1, 2: 1})
            self.assertEqual(M.usage.boards(os.getpid()), [0])
        with mock.patch.object(M.usage, "nvidia", return_value=None):
            self.assertIsNone(M.usage.energy(M.usage.boards(1)))

    @mock.patch("http.client.HTTPConnection")
    def test_cache_is_included_in_strata_prompt_and_separate_in_llama(self, conn):
        response = conn.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps({
            "totals": {"prompt_tokens": 30, "reused": 25, "output_tokens": 6, "prompt_ms": 100, "decode_ms": 400},
            "live": {"state": "idle"}, "engine": {"model": "demo"}, "hardware": {"gpu_power": 55},
        }).encode()
        for runtime in ("PolyStrata", "Strata"):
            self.assertEqual(M.usage.metrics(8080, {"runtime": runtime}), ((5, 25, 6, .5), False, 55, "demo", []))
        response.read.return_value = (b"llamacpp:prompt_tokens_total 5\nllamacpp:prompt_tokens_cached_total 25\n"
                                      b"llamacpp:tokens_predicted_total 6\nllamacpp:prompt_seconds_total 0.1\n"
                                      b"llamacpp:tokens_predicted_seconds_total 0.4\nllamacpp:requests_processing 0\n")
        self.assertEqual(M.usage.metrics(8081, {"runtime": "llama.cpp", "model_name": "demo"}),
                         ((5, 25, 6, .5), False, None, "demo", []))


class StudioTest(unittest.TestCase):
    def setUp(self):
        self.starts, self.answers = [], []

        def run(cmd, *a, **k):
            if cmd[0] == "systemd-run":
                self.starts.append(cmd)
            if cmd[0] == "systemd-run" or cmd[:3] == ["systemctl", "--user", "reset-failed"]:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return real_run(cmd, *a, **k)
        for p in (mock.patch.object(M.strata, "executable", return_value=""),
                  mock.patch("benchmark.HISTORY", SANDBOX / self._testMethodName),
                  mock.patch.object(M, "outside_server", return_value=None),
                  mock.patch.object(M.usage, "start"), mock.patch.object(M.usage, "checkpoint"),
                  mock.patch.object(M.subprocess, "run", run),
                  mock.patch.object(QMessageBox, "question", lambda *a, **k: self.answers.pop(0) if self.answers else Yes),
                  mock.patch.object(QMessageBox, "warning", lambda *a, **k: None),
                  mock.patch.object(I, "free_gb", lambda path: 1000),          # the 90 GB test sizes fit on any disk
                  mock.patch.object(M, "studio_changes", lambda: ("Up to date", ""))):  # no git fetch from GitHub
            p.start()
            self.addCleanup(p.stop)
        with mock.patch.object(M.Manager, "check_updates"):
            self.w = M.Manager()
        self.w.timer.stop()
        self.w.update_timer.stop()
        self.row = self.w.rows["--prompt-batch"]

    def tearDown(self):
        self.w.deleteLater()

    def running(self):
        self.w.poll = lambda: None                      # keep the server state set here
        self.w.srv = {"source": "app", "loaded": self.w.selected()[0], "label": "test", "running": (1, 19999, "test")}

    def image_page(self):
        page = self.w.images
        page.store = SANDBOX / self._testMethodName
        page.install = images.Installation(page.store, page.store / "python", page.store)
        page.store.mkdir()
        (page.store / "main.py").touch()
        page.install.python.touch()
        files = mock.patch.dict(images.FILES, {k: (repo, 1, sha) for k, (repo, _, sha) in images.FILES.items()})
        files.start()
        self.addCleanup(files.stop)
        for model in images.MODELS.values():
            for name in model.files():
                path = page.store / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
        self.w.nav[-1].click()
        page.reset()
        return page

    def test_image_prompt_enter_and_preview(self):
        p = self.image_page()
        p.attach(QImage(1280, 800, QImage.Format.Format_RGB32))
        self.assertTrue(p.guide.text().startswith("Original"))
        p.set_size(512, 512)
        self.assertIn("Center crop", p.guide.text())
        p.prompt.setPlainText("Boat")
        with mock.patch.object(p, "engine_available", return_value=False) as generate:
            QTest.keyClick(p.prompt, Qt.Key.Key_Return)
            QTest.keyClick(p.prompt, Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier)
            self.assertEqual(generate.call_count, 2)
            self.assertEqual(p.prompt.toPlainText(), "Boat")
            QTest.keyClick(p.prompt, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
            self.assertIn("\n", p.prompt.toPlainText())
            self.assertEqual(generate.call_count, 2)

    def test_image_enhancement_previews_text_or_image_and_keeps_the_original_until_accepted(self):
        p = self.image_page()
        assistant = p.install.models / images.EXTRAS["assistant"][1][0]
        assistant.write_bytes(b"x")
        p.refresh_models()
        p.engine = mock.Mock(process=None, shared=False)
        p.engine.start.return_value = None
        p.engine.suggest.return_value = "Two red boats"
        p.background.run = lambda fn, done: done(fn())
        self.assertFalse(p.suggest.isEnabled())
        p.prompt.setPlainText("Boats")
        p.suggest.click()
        p.engine.suggest.assert_called_once_with(None, "Boats", p.cancelled)
        self.assertEqual(p.prompt.toPlainText(), "Boats")
        self.assertEqual(p.suggestion.toPlainText(), "Two red boats")
        p.suggestion.setPlainText("Two blue boats")
        p.use_suggestion.click()
        self.assertEqual(p.prompt.toPlainText(), "Two blue boats")
        p.prompt.undo()
        self.assertEqual(p.prompt.toPlainText(), "Boats")
        p.prompt.clear()
        p.attach(QImage(128, 128, QImage.Format.Format_RGB32))
        p.suggest.click()
        self.assertTrue(p.engine.suggest.call_args.args[0].startswith(b"\x89PNG"))
        p.discard.click()
        self.assertFalse(p.prompt.toPlainText())

    def test_image_prompt_writer_uses_heretic_encoder_for_text_and_image(self):
        p = self.image_page()
        writer = p.install.models / images.EXTRAS["assistant"][1][0]
        writer.write_bytes(b"x")
        engine = mock.Mock()
        engine.execute.return_value = "Detailed prompt"
        graph = images.Engine.suggest(engine, None, "A red boat", mock.Mock())
        self.assertEqual(graph, "Detailed prompt")
        clip = engine.execute.call_args.args[0]["clip"]["inputs"]
        self.assertEqual(clip["clip_name"], images.ASSISTANT + ".safetensors")
        self.assertNotIn("images.image1", engine.execute.call_args.args[0]["suggest"]["inputs"])
        instruction = engine.execute.call_args.args[0]["suggest"]["inputs"]["prompt"]
        self.assertIn("Follow the idea exactly", instruction)
        self.assertNotIn("soles", instruction.split("Idea:")[0])
        engine.upload.return_value = "reference.png"
        images.Engine.suggest(engine, b"png", "", mock.Mock())
        graph = engine.execute.call_args.args[0]
        self.assertEqual(graph["suggest"]["inputs"]["images.image1"], ["source", 0])
        self.assertEqual(graph["clip"]["inputs"]["clip_name"], images.ASSISTANT + ".safetensors")
        self.assertIn("Remaster", graph["suggest"]["inputs"]["prompt"])
        self.assertIn("Follow the goal exactly", graph["suggest"]["inputs"]["prompt"])

    def test_create_chat_reimagines_a_screenshot_and_keeps_it_for_followups(self):
        p = self.image_page()
        (p.install.models / images.EXTRAS["assistant"][1][0]).write_bytes(b"x")
        p.refresh_models()
        c = self.w.create
        self.w.nav[4].click()
        self.assertIs(self.w.pages.currentWidget(), c)
        self.assertFalse(self.w.server_controls.isVisible())
        p.engine = mock.Mock(process=None, shared=False)
        p.engine.start.return_value = None
        p.engine.suggest.return_value = "A detailed remastered scene"
        output = QImage(64, 48, QImage.Format.Format_RGB32)
        output.fill(Qt.GlobalColor.red)
        p.engine.render.return_value = (
            png(output.scaled(1280, 720, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)), .2)
        p.engine.upload.side_effect = lambda data: data

        def sync(fn, done):
            try:
                value = fn()
            except Exception as err:
                value = err
            done(value)

        p.background.run = sync
        screenshot = QImage(256, 144, QImage.Format.Format_RGB32)
        screenshot.fill(Qt.GlobalColor.blue)
        c.attach(screenshot)
        c.input.setPlainText("Remaster this scene in a warmer style")
        c.send()
        self.assertFalse(c.busy)
        self.assertFalse(c.last_image.isNull())
        self.assertEqual(c.turns[1]["prompt"], "A detailed remastered scene")
        self.assertEqual(c.last_image.size().width(), 1280)
        self.assertEqual(c.last_image.size().height(), 720)
        self.assertTrue(c.turns[1]["path"].is_file())
        self.assertTrue(c.turns[1]["path"].with_suffix(".json").is_file())
        call = p.engine.render.call_args
        self.assertEqual(call.args[0], "turbo")
        self.assertEqual(call.args[2:4], (1280, 736))
        self.assertIsNotNone(call.args[5])
        self.assertTrue(p.engine.suggest.call_args.args[0].startswith(b"\x89PNG"))
        c.input.setPlainText("Make the lighting cooler")
        c.send()
        self.assertEqual(p.engine.suggest.call_args.args[0][:4], b"\x89PNG")
        self.assertIsNotNone(p.engine.render.call_args.args[5])
        self.assertEqual(len([turn for turn in c.turns if turn["role"] == "assistant"]), 2)
        c.new_chat()
        self.assertEqual(c.turns, [])
        self.assertTrue(c.last_image.isNull())
        self.assertTrue(c.new.isEnabled())

    def test_create_chat_uses_installed_omni_lora_with_qwen_base(self):
        p = self.image_page()
        (p.install.models / images.EXTRAS["assistant"][1][0]).write_bytes(b"x")
        lora = p.install.models / "loras" / "qwen" / "chatrlabs-omni-lora-v0.2-bf16.safetensors"
        lora.parent.mkdir(parents=True)
        lora.write_bytes(b"x")
        p.refresh_models()
        c = self.w.create
        p.engine = mock.Mock(process=None, shared=False)
        p.engine.start.return_value = None
        p.engine.suggest.return_value = "A detailed scene"
        output = QImage(64, 64, QImage.Format.Format_RGB32)
        output.fill(Qt.GlobalColor.green)
        p.engine.render.return_value = (png(output), .2)
        p.engine.upload.side_effect = lambda data: data

        def sync(fn, done):
            try:
                value = fn()
            except Exception as err:
                value = err
            done(value)

        p.background.run = sync
        c.input.setPlainText("A quiet forest")
        c.send()
        call = p.engine.render.call_args
        self.assertEqual(call.args[0], "qwen")
        self.assertEqual(call.kwargs["lora"], lora.name)
        self.assertEqual(call.kwargs["strength"], 1.0)
        self.assertEqual(call.kwargs["steps"], 35)
        self.assertEqual(call.kwargs["cfg"], 5.0)
        self.assertIn("chatrlabs-omni-lora-v0.2-bf16", c.turns[-1]["path"].with_suffix(".json").read_text())

    def test_create_chat_starts_a_missing_model_download_automatically(self):
        p = self.image_page()
        c = self.w.create
        self.w.nav[4].click()
        c.input.setPlainText("A stone bridge")
        with mock.patch.object(p, "model_details") as get:
            c.send()
            get.assert_called_once_with("assistant", download=True)
        self.assertFalse(c.busy)
        self.assertIn("Getting the prompt writer ready", c.turns[-1]["label"].text())
        self.assertEqual(c.input.toPlainText(), "A stone bridge")

    def test_create_chat_keeps_browsing_available_and_reports_failures(self):
        p = self.image_page()
        (p.install.models / images.EXTRAS["assistant"][1][0]).write_bytes(b"x")
        p.refresh_models()
        c = self.w.create
        c.input.setPlainText("A quiet forest")
        p.engine = mock.Mock(process=None, shared=False)
        p.engine.start.return_value = None
        p.engine.suggest.side_effect = RuntimeError("engine unavailable")

        def sync(fn, done):
            try:
                value = fn()
            except Exception as err:
                value = err
            done(value)

        p.background.run = sync
        c.send()
        self.assertFalse(c.busy)
        self.assertTrue(p.search.isEnabled())
        self.assertIn("engine unavailable", c.turns[-1]["label"].text())
        p.active = True
        c.input.setPlainText("Another image")
        c.send()
        self.assertIn("still running", c.turns[-1]["label"].text())

    def test_image_negative_prompt_combines_per_model_and_survives_restore(self):
        p = self.image_page()
        p.prompt.setPlainText("Boats")
        p.models["fibo"].click()
        p.tuning["fibo"]["negative"] = "fog"
        p.negative.setText("text")
        folder, info = p.snapshot("Boats")
        self.assertEqual(result_settings(info, "flux")["cfg"], 2)
        self.assertEqual(result_settings(info, "fibo")["cfg"], 5)
        self.assertEqual(result_settings(info, "fibo")["negative"], "text, fog")
        self.assertEqual(p.tuning["flux"]["cfg"], 1)
        p.reset()
        self.assertFalse(p.negative.text())
        p.restore(folder / "run.json")
        self.assertEqual(p.negative.text(), "text")
        p.models["fibo"].click()
        p.sweep = combinations(p.tuning["flux"], "4,8", "1, 2", "")
        p.update_action()
        self.assertFalse(p.go.isEnabled())
        p.negative.clear()
        self.assertTrue(p.go.isEnabled())

    def test_image_sessions_keep_groups_and_delete_only_the_selected_run(self):
        p = self.image_page()
        p.prompt.setPlainText("Sailboat")
        p.attach(QImage(512, 512, QImage.Format.Format_RGB32))
        setup, _ = p.snapshot("Trip")
        folder, info = p.snapshot()
        path = folder / "run.json"
        info["results"]["flux"] = 1.
        p.write_info(path, info)
        for name in ("flux.png", "flux-4x.png", "flux.safetensors"):
            (folder / name).write_bytes((folder / "input.png").read_bytes())
        p.restore(path)
        p.change_session(path, "title", "Sunset")
        p.change_session(path, "group", "Lake")
        p.toggle_favorite("flux")
        self.assertIn("Sunset", p.history.item(0).text())
        self.assertIn("Lake", p.history.item(0).text())
        self.assertEqual(p.prompt.toPlainText(), "Sailboat")
        p.session_type.setCurrentIndex(2)
        self.assertEqual(p.history.count(), 1)
        self.assertIn("Saved setup", p.history.item(0).text())
        p.session_type.setCurrentIndex(0)
        p.groups.setCurrentIndex(p.groups.findData("Lake"))
        self.assertEqual(p.history.count(), 1)
        with mock.patch.object(QMessageBox, "exec", return_value=QMessageBox.StandardButton.Cancel):
            p.delete_session(path)
        self.assertTrue(path.exists())
        with mock.patch.object(QMessageBox, "exec", return_value=Yes):
            other = folder / "personal.png"
            other.touch()
            with mock.patch.object(QMessageBox, "warning") as warn:
                p.delete_session(path)
                warn.assert_called_once()
            self.assertTrue(other.is_file())
            self.assertTrue((folder / "flux.png").exists())
            other.unlink()
            p.delete_session(path)
        self.assertFalse(folder.exists())
        self.assertIsNone(p.current)
        self.assertTrue((setup / "input.png").is_file())
        self.assertEqual(p.history.count(), 1)

    def test_image_catalog_reuses_components_and_protects_local_files(self):
        p = self.image_page()
        name = images.MODELS["flux"].files()[0]
        path = p.install.models / name
        path.unlink()
        p.refresh_models()
        dialog = image_catalog.ModelDetails(p, "flux")
        self.assertEqual(dialog.missing, [name])
        p.search.setText("mosche-brain to download")
        self.assertFalse(p.model_rows["flux"].isHidden())
        self.assertTrue(p.model_rows["fibo"].isHidden())
        self.assertFalse(p.models["flux"].isEnabled())
        self.assertIn("Download", p.tuners["flux"].toolTip())
        self.assertTrue(dialog.action.isEnabled())
        self.assertEqual(dialog.files.text().count("Installed"), 2)
        path.write_bytes(b"wrong size")
        dialog = image_catalog.ModelDetails(p, "flux")
        self.assertFalse(dialog.action.isEnabled())
        self.assertIn("Move it aside", dialog.status.text())
        (p.install.models / images.MODELS["minimax"].files()[0]).unlink()
        dialog = image_catalog.ModelDetails(p, "minimax")
        self.assertFalse(dialog.action.isEnabled())
        p.search.setText("Fibo Dev BF16")
        self.assertFalse(p.model_rows["fibo_bf16"].isHidden())
        self.assertTrue(p.model_rows["fibo"].isHidden())
        dialog = image_catalog.ModelDetails(p, "fibo_bf16")
        self.assertIn("Comfy-Org", dialog.note.text())
        self.assertIn("BF16", p.models["fibo_bf16"].text())
        self.assertIn("mosche-brain", p.models["flux"].toolTip())
        self.assertEqual(dialog.action.text(), "Verify files")
        p.all.click()
        self.assertEqual(p.selected(), ["fibo", "fibo_bf16"])
        p.search.setText("unknown release")
        self.assertIn("No matching", p.filter_note.text())

    def test_image_download_reserves_only_affected_files_and_keeps_generation_available(self):
        p = self.image_page()
        p.prompt.setPlainText("Sailboat")
        for name in images.MODELS["qwen"].files():
            (p.install.models / name).unlink()
        p.refresh_models()
        pending = []
        p.background.run = lambda fn, done: pending.append((fn, done))
        p.tuners["qwen"].click()
        self.assertFalse(p.setup.isEnabled())
        self.assertTrue(p.go.isEnabled() and p.search.isEnabled())
        self.assertFalse(image_catalog.ModelDetails(p, "turbo").action.isEnabled())
        self.assertTrue(image_catalog.ModelDetails(p, "flux").action.isEnabled())
        p.tuners["qwen"].click()
        fn, done = pending.pop()
        with self.assertRaises(InterruptedError):
            fn()
        done(InterruptedError())
        self.assertTrue(p.setup.isEnabled())
        p.tuners["qwen"].click()
        for name in images.MODELS["qwen"].files():
            (p.install.models / name).write_bytes(b"x")
        pending.pop()[1](None)
        self.assertTrue(p.models["qwen"].isEnabled())
        self.assertFalse(p.file_tasks)

    def test_image_removal_keeps_shared_files_and_protects_queued_models(self):
        p = self.image_page()
        weights, encoder, decoder = [p.install.models / name for name in images.MODELS["fibo"].files()]
        with mock.patch("image_page.QFile.moveToTrash", side_effect=lambda path: (True, Path(path).unlink())) as trash:
            p.pending.append(mock.Mock(info={"models": ["fibo"]}))
            p.remove_model("fibo")
            trash.assert_not_called()
            p.pending.clear()
            self.answers.append(No)
            p.remove_model("fibo")
            trash.assert_not_called()
            p.remove_model("fibo")
            trash.assert_called_once_with(str(weights))
        self.assertTrue(encoder.is_file() and decoder.is_file())
        self.assertFalse(p.models["fibo"].isEnabled())
        self.assertTrue(p.models["flux"].isEnabled())

    def test_images_create_edit_and_compare_exclude_restricted_model(self):
        p = self.image_page()
        self.assertIs(self.w.pages.currentWidget(), p)
        self.assertEqual(p.selected(), ["flux"])
        self.assertFalse(p.go.isEnabled())
        self.assertFalse(p.models["edit"].isEnabled())
        p.prompt.setPlainText("Paint the boat green")
        p.attach(QImage(160, 100, QImage.Format.Format_RGB32))
        p.all.click()
        self.assertEqual(set(p.selected()), images.MODELS.keys() - {"minimax"})
        self.assertEqual(p.dimensions(), (1280, 800))
        p.seed.setText("1234")
        p.snapshot("Boat")
        p.new.click()
        p.restore(p.history.item(0))
        self.assertEqual(p.seed.text(), "1234")
        self.assertEqual(p.prompt.toPlainText(), "Paint the boat green")
        self.assertEqual(p.source.width(), 160)
        self.assertTrue(p.models["edit"].isChecked())
        p.remove.click()
        self.assertNotIn("edit", p.selected())
        self.assertTrue(p.source.isNull())

    def test_minimax_only_remembers_licence_acceptance(self):
        p = self.image_page()
        self.addCleanup(p.settings.remove, "minimaxLicenceAccepted")
        p.prompt.setPlainText("Sailboat")
        p.models["minimax"].click()
        self.w.srv = {}
        self.answers = [No, Yes, No]
        with mock.patch.object(p, "start_engine") as start:
            p.go.click()
            start.assert_not_called()
            p.go.click()
            start.assert_called_once()
            p.go.click()
            self.assertEqual(start.call_count, 2)
            self.assertEqual(self.answers, [No])

    def test_images_keep_partial_results_and_share_one_seed(self):
        p = self.image_page()
        p.prompt.setPlainText("Sailboat")
        p.models["fibo"].click()
        p.seed.setText("51")
        self.w.srv = {"source": "app", "health": {"loaded": False}, "label": "idle"}
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=True)
        p.engine.start.return_value = None
        image = p.store / "result.png"
        self.assertTrue(QImage(1024, 1024, QImage.Format.Format_RGB32).save(str(image)))
        p.engine.render.side_effect = [(image.read_bytes(), 3.2), RuntimeError("Not enough memory")]

        def sync(fn, done):
            try:
                value = fn()
            except RuntimeError as err:
                value = err
            done(value)
        p.background.run = sync
        p.go.click()
        self.assertFalse(p.active)
        self.assertEqual([call.args[:5] for call in p.engine.render.call_args_list],
                         [(key, "Sailboat", 1024, 1024, 51) for key in ("flux", "fibo")])
        self.assertIn("Fibo 2.0 Dev: Not enough memory", p.message.text())
        self.assertTrue((p.current / "flux.png").exists())
        p.reset()
        p.restore(p.history.item(0))
        self.assertEqual(list(p.pictures), ["flux"])

    def test_image_queue_keeps_browsing_and_new_edits_separate_from_running_batch(self):
        p = self.image_page()
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=False)
        p.engine.start.return_value = None
        p.engine.upload.side_effect = lambda data: data
        started, resume = threading.Event(), threading.Event()
        finished = QSignalSpy(p.finished)

        def render(key, prompt, w, h, seed, source, cancelled, **settings):
            started.set()
            if not resume.wait(5):
                raise TimeoutError
            return source, 1.

        p.engine.render.side_effect = render
        paths = []
        for color in ("red", "green", "blue"):
            image = QImage(256, 256, QImage.Format.Format_RGB32)
            image.fill(getattr(Qt.GlobalColor, color))
            paths.append(str(p.store / f"{color}.png"))
            image.save(paths[-1])
        p.load_files(paths[:2])
        p.set_size(256, 256)
        p.prompt.setPlainText("First")
        p.seed.setText("13")
        p.go.click()
        first = p.current
        try:
            end = time.monotonic() + 5
            while not started.is_set() and time.monotonic() < end:
                QTest.qWait(10)
            self.assertTrue(started.is_set())
            self.assertTrue(p.history.isEnabled() and p.prompt.isEnabled() and p.search.isEnabled())
            self.assertTrue(p.model_in_use("flux"))
            self.assertFalse(p.model_in_use("fibo"))
            self.assertFalse(p.setup.isEnabled() or p.suggest.isEnabled())
            p.new.click()
            p.load_files(paths[2:])
            p.set_size(256, 256)
            p.prompt.setPlainText("Second")
            p.runs.setValue(2)
            p.seed.setText("47")
            p.tuning["flux"]["steps"] = 7
            self.assertEqual(p.go.text(), "Queue 2 images")
            QTest.keyClick(p.prompt, Qt.Key.Key_Return)
            p.tuning["flux"]["steps"] = 9
            p.prompt.setPlainText("Third")
            p.runs.setValue(1)
            p.go.click()
            self.assertIn("Queued #2", p.history.item(0).text())
            self.assertIn("2 queued", p.activity.text())
            self.assertEqual(p.engine.start.call_count, 1)
            p.history.itemClicked.emit(p.history.item(2))
            self.assertEqual(p.current, first)
            p.prompt.setPlainText("Unsubmitted draft")
            p.change_session(first / "run.json", "title", "Renamed")
            with mock.patch.object(QMessageBox, "exec", return_value=Yes) as confirm:
                p.delete_session(first / "run.json")
                p.delete_session(p.history.item(0).data(Qt.ItemDataRole.UserRole))
                confirm.assert_not_called()
        finally:
            resume.set()
        self.assertTrue(finished.wait(5000))
        self.assertFalse(p.active)
        self.assertEqual(p.current, first)
        self.assertEqual(p.prompt.toPlainText(), "Unsubmitted draft")
        self.assertEqual(p.pictures, {"flux": first / "flux.png"})
        self.assertEqual(json.loads((first / "run.json").read_text())["title"], "Renamed")
        calls = p.engine.render.call_args_list
        self.assertEqual([(c.args[1], c.args[4]) for c in calls],
                         [("First", 13), ("First", 13), ("Second", 47), ("Second", 48), ("Third", 47)])
        self.assertEqual([c.kwargs["steps"] for c in calls[2:]], [7, 7, 9])
        for path, info in p.records.values():
            self.assertEqual(len(info["results"]), 2 if info["prompt"] == "Second" else 1)
            self.assertEqual((path.parent / "flux.png").read_bytes(), (p.store / info["filename"]).read_bytes())

    def test_image_queue_skips_removed_cancelled_and_failed_runs_and_stops_on_close(self):
        p = self.image_page()
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=False)
        p.background.run = mock.Mock()
        finished = QSignalSpy(p.finished)
        for prompt in ("Cancel", "Remove", "Fail", "Last", "Never"):
            p.prompt.setPlainText(prompt)
            p.go.click()
        p.unqueue(p.pending[0])
        p.stop.click()
        p.background.run.call_args.args[1](InterruptedError())
        self.assertEqual(p.running.info["prompt"], "Fail")
        self.assertFalse(p.cancelled.is_set())
        p.background.run.call_args.args[1](OSError("Engine stopped"))
        self.assertEqual(p.running.info["prompt"], "Last")
        self.assertEqual(len(finished), 0)
        self.w.close()
        self.assertTrue(p.cancelled.is_set())
        p.background.run.call_args.args[1](InterruptedError())
        self.assertEqual(len(finished), 1)
        self.assertEqual(p.background.run.call_count, 3)
        self.assertFalse(p.active)

    def test_repeat_edits_keep_matching_seeds_canvas_and_tuning_in_history(self):
        p = self.image_page()
        p.attach(QImage(640, 480, QImage.Format.Format_RGB32))
        p.prompt.setPlainText("Sailboat")
        p.models["edit"].click()
        p.tuning["flux"] = {"steps": 7, "cfg": 1.5}
        p.runs.setValue(2)
        p.set_size(2048, 256)
        self.assertFalse(p.go.isEnabled())
        p.set_size(513, 373)
        self.assertEqual(p.shape.currentText(), "Custom")
        self.assertEqual(p.go.text(), "Generate 4 images")
        p.seed.setText("2147483647")
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=True)
        p.engine.start.return_value = None
        p.engine.render.side_effect = lambda *args, **kw: (p.engine.upload.call_args.args[0], 1.5)
        p.background.run = lambda fn, done: done(fn())
        p.go.click()
        p.engine.upload.assert_called_once()
        calls = p.engine.render.call_args_list
        self.assertEqual([c.args[:5] for c in calls], [
            (key, "Sailboat", 544, 384, seed) for key in ("flux", "edit") for seed in (2147483647, 0)])
        self.assertEqual(calls[0].kwargs, p.tuning["flux"])
        self.assertEqual(calls[2].kwargs, {"steps": 4, "cfg": 1})
        p.reset()
        p.restore(p.history.item(0))
        self.assertEqual(p.dimensions(), (513, 373))
        self.assertEqual(p.runs.value(), 2)
        self.assertEqual(p.tuning["flux"], {"steps": 7, "cfg": 1.5})
        self.assertEqual(list(p.pictures), ["flux", "flux-2", "edit", "edit-2"])
        for path in p.pictures.values():
            image = QImage(str(path))
            self.assertEqual((image.width(), image.height()), p.dimensions())
        self.assertIn("Seed 0", p.result_details("flux-2"))
        self.assertEqual(p.ordered(p.pictures), ["flux", "edit", "flux-2", "edit-2"])
        self.assertFalse(p.match_ratio.isHidden())
        p.match_ratio.click()
        self.assertEqual(p.dimensions(), (513, 385))
        p.set_size(640, 480)
        self.assertEqual(p.info["size"], [513, 373])

    def test_images_restore_legacy_preset_and_timing(self):
        p = self.image_page()
        p.prompt.setPlainText("Boat")
        folder, info = p.snapshot()
        for key in ("size", "runs", "tuning"):
            del info[key]
        info.update(shape=1, results={"flux": 4.5})
        (folder / "run.json").write_text(json.dumps(info))
        QImage(16, 16, QImage.Format.Format_RGB32).save(str(folder / "flux.png"))
        p.restore(p.history.item(0))
        self.assertEqual(p.dimensions(), (1344, 768))
        self.assertEqual(list(p.pictures), ["flux"])
        self.assertIn("16 steps", p.result_details("flux"))

    def test_lora_pairs_restore_settings_and_block_missing_files(self):
        p = self.image_page()
        p.prompt.setPlainText("Boat")
        path = p.install.models / "loras/flux/style.safetensors"
        path.parent.mkdir(parents=True)
        path.touch()
        self.assertEqual(p.install.loras("flux"), [path.name])
        self.assertEqual(p.install.loras("fibo"), [])
        p.tuning["flux"].update(lora=path.name, strength=.7, compare=True, cfg=2, negative="text")
        p.set_size(256, 256)
        p.runs.setValue(2)
        p.seed.setText("123")
        self.assertEqual(p.go.text(), "Generate 4 images")
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=True)
        p.engine.start.return_value = None
        image = p.store / "output.png"
        QImage(256, 256, QImage.Format.Format_RGB32).save(str(image))
        p.engine.render.return_value = image.read_bytes(), 1.
        p.background.run = lambda fn, done: done(fn())
        p.go.click()
        calls = p.engine.render.call_args_list
        self.assertEqual([c.args[4] for c in calls], [123, 124, 123, 124])
        self.assertEqual([c.kwargs.get("lora") for c in calls], [None, None, path.name, path.name])
        self.assertTrue(all(c.kwargs["negative"] == "text" and "compare" not in c.kwargs for c in calls))
        p.reset()
        p.restore(p.history.item(0))
        self.assertEqual(p.ordered(p.pictures), ["flux-base", "flux", "flux-2-base", "flux-2"])
        self.assertNotIn("style", p.result_details("flux-base"))
        self.assertIn("style 0.7", p.result_details("flux-2"))
        self.assertTrue(p.tuning["flux"]["compare"])
        path.unlink()
        p.refresh_models()
        self.assertFalse(p.go.isEnabled())
        self.assertIn("Missing LoRA", p.message.text())

    def test_forceedit_follows_only_the_chosen_variation_and_survives_history(self):
        p = self.image_page()
        adapter = p.install.models / "loras/flux" / images.FORCEEDIT["flux"]
        adapter.parent.mkdir(parents=True)
        adapter.touch()
        p.attach(QImage(512, 320, QImage.Format.Format_RGB32))
        p.set_size(512, 320)
        p.prompt.setPlainText("Blue carpet")
        p.tuning["flux"].update(lora=adapter.name, strength=1., compare=True, pab=True)
        p.runs.setValue(2)
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=False)
        p.engine.start.return_value = None
        p.background.run = lambda fn, done: done(fn())

        def render(*args, **settings):
            if "anchor_out" in settings:
                path = settings["anchor_out"]
                path.write_bytes(path.stem.encode())
            return p.engine.upload.call_args.args[0], 1.

        p.engine.render.side_effect = render
        p.go.click()
        self.assertFalse((p.current / "flux-base.safetensors").exists())
        self.assertIn("ForceEdit", p.result_title("flux-2"))
        with mock.patch.object(QDialog, "exec", return_value=2):
            p.inspect("flux-2")
        p.prompt.setPlainText("Green doors")
        folder, info = p.snapshot("Continue")
        self.assertEqual(info["anchor"], "flux")
        self.assertEqual((folder / "input.safetensors").read_bytes(), b"flux-2")
        p.reset()
        p.restore(p.history.item(0))
        p.go.click()
        call = p.engine.render.call_args.kwargs
        self.assertEqual(call["anchor_in"].read_bytes(), b"flux-2")
        self.assertNotEqual(call["anchor_in"], call["anchor_out"])
        p.set_size(511, 320)
        self.assertNotIn("anchor", p.snapshot()[1])
        p.attach(p.source)
        self.assertIsNone(p.anchor)

    def test_small_desktop_keeps_actions_visible_and_mask_tools_accept_keys(self):
        p = self.image_page()
        image = QImage(1280, 720, QImage.Format.Format_RGB32)
        p.attach(image)
        self.w.resize(960, 512)
        self.w.show()
        app.processEvents()
        self.assertLessEqual(self.w.height(), 512)
        self.assertTrue(self.w.rect().contains(p.go.mapTo(self.w, p.go.rect().bottomRight())))
        original = blank(image.size())
        dialog = MaskDialog(p, image, original)
        dialog.show()
        app.processEvents()
        self.assertLessEqual(dialog.height(), dialog.screen().availableSize().height())
        c = dialog.canvas
        self.assertTrue(c.focusPolicy() & Qt.FocusPolicy.TabFocus)
        c.setFocus()
        QTest.keyClick(c, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        QTest.keyClick(c, Qt.Key.Key_Down)
        QTest.keyClick(c, Qt.Key.Key_Space)
        self.assertEqual(c.mask.pixelColor(649, 360).red(), 255)
        self.assertEqual(original.pixelColor(649, 360).red(), 0)
        dialog.modify("Undo")
        self.assertEqual(c.mask, original)
        dialog.mode.setCurrentText("Select similar color")
        with mock.patch.object(dialog, "select") as select:
            QTest.keyClick(c, Qt.Key.Key_Space)
            select.assert_called_once_with(QPointF(649.5, 360.5))
        dialog.reject()

    def test_extension_preset_restores_framing_and_only_fills_edges_at_full_strength(self):
        p = self.image_page()
        p.attach(QImage(512, 384, QImage.Format.Format_RGB32))
        p.preset(p.shape.findText("16:9"))
        p.amount.setValue(45)
        p.expand.click()
        self.assertEqual(p.amount.value(), 100)
        self.assertFalse(p.amount.isEnabled())
        _, preset = p.snapshot("Wide edit")
        p.expand.click()
        self.assertEqual(p.amount.value(), 45)
        p.attach(QImage(800, 600, QImage.Format.Format_RGB32))
        p.apply_preset(preset)
        self.assertEqual(p.dimensions(), (1280, 720))
        self.assertTrue(p.expand.isChecked())
        self.assertTrue(p.crop_note.isHidden())
        p.expand.click()
        p.mask = blank(p.source.size())
        with mock.patch.object(QMessageBox, "information") as note:
            p.apply_preset(preset)
            note.assert_called_once()
        self.assertFalse(p.expand.isChecked())
        self.assertFalse(p.mask.isNull())

    def test_open_comparison_stays_on_its_batch_input(self):
        p = self.image_page()
        original = blank(QImage(512, 320, QImage.Format.Format_RGB32).size())
        p.attach(original)
        p.set_size(512, 320)
        p.current, p.info = p.snapshot()
        for i, key in enumerate(("flux", "flux-2")):
            path = p.current / f"{key}.png"
            original.save(str(path))
            p.pictures[key] = path
            p.info["results"][key] = {"seed": i, "seconds": 1}
        p.active = True

        def navigate(dialog):
            self.assertTrue(any("Hold Space" in label.text() for label in dialog.findChildren(M.QLabel)))
            other = p.store / "other.png"
            image = original.copy()
            image.fill(Qt.GlobalColor.red)
            image.save(str(other))
            p.pictures = {"flux-2": other}
            p.info = {"results": {"flux-2": {"seed": 99}}}
            next(b for b in dialog.findChildren(M.QPushButton) if b.accessibleName() == "Right").click()
            self.assertEqual(dialog.findChild(Comparison).image, original)
            self.assertTrue(any("Seed 1 " in label.text() for label in dialog.findChildren(M.QLabel)))
            return 0

        with mock.patch.object(QDialog, "exec", navigate):
            p.inspect("flux")

    def test_batch_skips_fitting_and_disappearing_files_without_losing_later_inputs(self):
        p = self.image_page()
        paths = [str(p.store / name) for name in ("fits.png", "one.png", "lost.png", "two.png")]
        for i, path in enumerate(paths):
            image = QImage(512 if i else 640, 320, QImage.Format.Format_RGB32)
            image.fill(Qt.GlobalColor.red)
            image.save(path)
        p.load_files(paths)
        p.set_size(640, 320)
        p.expand.click()
        p.prompt.setPlainText("Continue the scene")
        self.assertIn("1 skipped", p.batch_button.text())
        self.assertEqual(p.go.text(), "Generate 3 images")
        Path(paths[2]).unlink()
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=False)
        p.engine.start.return_value = None
        p.engine.render.side_effect = lambda *a, **kw: (Path(paths[0]).read_bytes(), 1.)
        p.background.run = lambda fn, done: done(fn())
        p.go.click()
        self.assertEqual(p.engine.render.call_count, 2)
        self.assertEqual([info["filename"] for _, info in p.records.values()], ["two.png", "one.png"])
        self.assertIn("Skipped 2", p.message.text())
        self.assertIn("lost.png", p.message.toolTip())
        self.assertFalse(p.batch)

    def test_edit_grid_keeps_values_on_cancel_and_updates_all_axes_on_apply(self):
        p = self.image_page()
        p.tuning["flux"].update(lora="style.safetensors", strength=1.)
        grid = combinations(p.tuning["flux"], "4,8", "1, 2", ".4,.8")
        p.sweep = grid
        p.update_action()

        def edit(dialog):
            steps, guidance, strength = dialog.findChildren(QLineEdit)
            self.assertEqual(steps.text(), "4, 8")
            self.assertEqual(guidance.text(), "1.0, 2.0")
            self.assertEqual(strength.text(), "0.4, 0.8")
            steps.setText("6,9,12")
            return accept

        for accept in (0, 1):
            with mock.patch.object(QDialog, "exec", edit):
                p.configure_grid()
            self.assertEqual(len(p.sweep), 12 if accept else 8)
        p.clear_grid.click()
        self.assertFalse(p.sweep)
        self.assertTrue(p.runs.isEnabled())

    def test_controlnet_is_visible_before_rendering_and_in_history(self):
        p = self.image_page()
        p.attach(QImage(512, 320, QImage.Format.Format_RGB32))
        p.models["flux"].setChecked(False)
        p.models["qwen"].setChecked(True)
        p.tuning["qwen"]["control"] = .8
        p.refresh_models()
        self.assertIn("ControlNet", p.tuners["qwen"].text())
        self.assertIn("ControlNet 0.8", p.models["qwen"].text())
        p.snapshot("Use outlines")
        self.assertIn("ControlNet 0.8", p.history.item(0).text())
        p.filename = "Long screenshot filename that fills the sidebar.png"
        p.snapshot()
        self.assertTrue(p.history.item(1).text().startswith("ControlNet 0.8"))

    def test_grid_runs_each_input_with_identical_seeds_and_records_settings(self):
        p = self.image_page()
        paths = [str(p.store / name) for name in ("first.png", "next.png")]
        for i, path in enumerate(paths):
            image = QImage(512, 320, QImage.Format.Format_RGB32)
            image.fill(Qt.GlobalColor.red if i else Qt.GlobalColor.blue)
            image.save(path)
        p.load_files(paths)
        p.set_size(512, 320)
        p.prompt.setPlainText("Blue carpet")
        p.amount.setValue(60)
        p.sweep = combinations(p.tuning["flux"], "4,8", "1, 2", "")
        p.update_action()
        self.assertEqual(p.go.text(), "Generate 8 images")
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=False)
        p.engine.start.return_value = None
        p.engine.render.side_effect = lambda *args, **kw: (p.engine.upload.call_args.args[0], 1.5)
        p.background.run = lambda fn, done: done(fn())
        p.go.click()
        calls = p.engine.render.call_args_list
        self.assertEqual(len({c.args[4] for c in calls}), 1)
        self.assertEqual([(c.kwargs["steps"], c.kwargs["cfg"]) for c in calls], [(4, 1), (4, 2), (8, 1), (8, 2)] * 2)
        self.assertTrue(all(c.kwargs["denoise"] == .6 for c in calls))
        self.assertEqual(p.history.count(), 2)
        self.assertEqual(p.info["filename"], "next.png")
        p.restore(p.history.item(1))
        self.assertEqual(p.info["filename"], "first.png")
        self.assertIn("8 steps · Guidance 2", p.result_title("flux-4"))
        with mock.patch.object(QDialog, "exec", return_value=2):
            p.inspect("flux-4")
        self.assertEqual(p.tuning["flux"], {"steps": 8, "cfg": 2})
        self.assertEqual(p.amount.value(), 60)
        self.assertFalse(p.sweep)
        self.assertFalse(p.batch)

    def test_favorite_and_branch_survive_reopen_and_preset_keeps_the_new_source(self):
        p = self.image_page()
        p.prompt.setPlainText("Boat")
        p.set_size(512, 320)
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=False)
        p.engine.start.return_value = None
        image = p.store / "output.png"
        QImage(512, 320, QImage.Format.Format_RGB32).save(str(image))
        p.engine.render.return_value = image.read_bytes(), 1.
        p.background.run = lambda fn, done: done(fn())
        p.go.click()
        origin = p.current
        p.toggle_favorite("flux")
        with mock.patch.object(QDialog, "exec", return_value=4):
            p.inspect("flux")
        self.assertEqual(p.dimensions(), (1024, 640))
        self.assertEqual(p.amount.value(), 35)
        child, _ = p.snapshot("Detail")
        p.reset()
        p.restore(child / "run.json")
        self.assertEqual(p.parent_edit, [origin.name, "flux"])
        p.session_type.setCurrentText("Favorites")
        self.assertEqual(p.history.count(), 1)
        with mock.patch.object(p, "inspect") as inspect:
            p.previous()
            inspect.assert_called_once_with("flux")
        self.assertEqual(p.current, origin)
        self.assertIn("flux", p.info["favorites"])
        source = QImage(333, 321, QImage.Format.Format_RGB32)
        p.attach(source)
        p.apply_preset(p.records[child.name][1])
        self.assertEqual(p.source, source)
        self.assertIsNone(p.parent_edit)
        self.assertEqual(p.dimensions(), (1024, 640))

    def test_upscale_saves_a_separate_copy_and_keeps_the_batch(self):
        p = self.image_page()
        p.prompt.setPlainText("Boat")
        p.set_size(256, 256)
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=False)
        p.engine.start.return_value = None
        image = p.store / "output.png"
        QImage(256, 256, QImage.Format.Format_RGB32).save(str(image))
        p.engine.render.return_value = image.read_bytes(), 1.
        p.background.run = lambda fn, done: done(fn())
        p.go.click()
        model = p.install.models / "upscale_models" / images.UPSCALER
        model.parent.mkdir()
        model.touch()
        original = p.pictures["flux"].read_bytes()
        QImage(1024, 1024, QImage.Format.Format_RGB32).save(str(image))
        p.engine.upscale.return_value = image.read_bytes(), 2.
        p.upscale("flux", QImage.fromData(original).size())
        self.assertEqual(p.large_path("flux").read_bytes(), image.read_bytes())
        self.assertEqual(p.pictures["flux"].read_bytes(), original)
        self.assertEqual(p.engine.render.call_count, 1)
        self.assertFalse(p.active)
        self.assertIn("1024 × 1024", p.message.text())

    def test_cancel_repeats_keeps_finished_images_and_stops_queue(self):
        p = self.image_page()
        p.prompt.setPlainText("Boat")
        p.set_size(256, 256)
        p.runs.setValue(3)
        p.stream = mock.Mock()
        p.engine = mock.Mock(process=None, shared=True)
        p.engine.start.return_value = None
        image = p.store / "output.png"
        QImage(256, 256, QImage.Format.Format_RGB32).save(str(image))

        def render(*args, **kwargs):
            if p.info["results"]:
                p.stop.click()
                return InterruptedError()
            return image.read_bytes(), 1.

        p.engine.render.side_effect = render
        p.background.run = lambda fn, done: done(fn())
        p.go.click()
        self.assertEqual(p.engine.render.call_count, 2)
        self.assertEqual(p.message.text(), "Cancelled. 1 saved.")
        p.reset()
        p.restore(p.history.item(0))
        self.assertEqual(list(p.pictures), ["flux"])

    def record_benchmark(self, name):
        self.running()
        self.w.srv.update(since=1, port=19999, health={"model": "test"})
        page = self.w.benchmarks
        page.run_name.setText(name)
        page.note.setText("Cold start")
        page.post = mock.Mock()
        page.begin()
        page.next_context()
        page.record({"usage": {"prompt_tokens": 512, "completion_tokens": 128},
                     "timings": {"cache_n": 0, "prompt_per_second": 100, "predicted_per_second": 10}}, 18)
        return page

    def test_benchmark_options_start_collapsed_and_keep_edits(self):
        page = self.w.benchmarks
        short, long = (size for _, size in page.lengths)
        fields = (short, long, page.output, page.runs, page.run_name, page.note)
        self.assertFalse(any(field.isVisibleTo(page) for field in fields))
        self.assertEqual(page.selected(), [("Short", 512)])
        self.assertTrue(page.run.isEnabled())
        page.mode.button(2).click()
        page.options.click()
        self.assertTrue(all(field.isVisibleTo(page) for field in fields))
        short.setCurrentIndex(0)
        page.runs.setValue(2)
        page.options.click()
        self.assertFalse(any(field.isVisibleTo(page) for field in fields))
        self.assertEqual(page.selected(), [("Short", 256), ("Long", 8192)])
        self.assertIn("4 measured runs", page.status.text())

    def test_prepare_glimmer_and_compare_without_saving(self):
        model = SANDBOX / "Muse-Glimmer-1.5-30B-IQ2_S.gguf"
        model.touch()
        draft = SANDBOX / "my draft.gguf"
        draft.touch()
        meta = {model: {"general.architecture": "muse-glimmer", "muse-glimmer.embedding_length": 6656},
                draft: {"general.architecture": "dflash", "dflash.selector_rank": 256, "dflash.embedding_length": 6656}}
        with mock.patch.object(llamacpp, "executable", return_value=sys.executable), \
                mock.patch.object(M, "gguf_meta", side_effect=lambda path: meta.get(Path(path), {})), \
                mock.patch.object(M, "run_engine_help", return_value="draft-dflash2"):
            p = llamacpp.register(model)
            self.addCleanup(p.unlink, missing_ok=True)
            original = p.read_bytes()
            self.w.refresh_models()
            self.w.choose_config(p)
            self.w.draft_options()
            with mock.patch.object(self.w.draft_run, "fetch") as fetch:
                self.w.draft_menu.actions()[0].trigger()
                self.assertIn("Muse-Glimmer-1.5-30B", fetch.call_args.args[0])
                self.assertTrue(fetch.call_args.kwargs["verify_existing"])
            with mock.patch.object(M.QFileDialog, "getOpenFileName", return_value=(str(draft), "")):
                self.w.choose_draft()
            self.assertEqual(self.w.rows["--spec-type"].get(), "draft-dflash2")
            self.w.other.setPlainText("--reasoning-effort low")
            seen = []

            def preview(dialog):
                seen.extend(dialog.plans)
                dialog.best = 1
                return QDialog.DialogCode.Accepted

            with mock.patch.object(M.tuning.TuneDialog, "exec", preview):
                self.w.tune_btn.click()
            self.assertIn(str(draft), seen[0][2]["args"])
            self.assertNotIn("--spec-type", seen[1][2]["args"])
            gpu = llamacpp.command(seen[0][2])
            self.assertGreater(int(gpu[gpu.index("--fit-target") + 1]), 1024)
            cpu = next(c for _, e, c in seen if e.get("--spec-draft-ngl") == "0")
            cpu = llamacpp.command(cpu)
            self.assertEqual(cpu[cpu.index("--fit-target") + 1], "1280")
            self.assertNotIn("--fit-target", seen[0][2]["args"])
            self.assertNotIn(str(draft), self.w.edited_config()["args"])
            self.assertEqual(p.read_bytes(), original)
            self.w.set_draft(draft)
            self.assertTrue(self.w.save())
            self.w.choose_config(p, force=True)
            self.assertEqual(self.w.rows["--spec-draft-model"].get(), str(draft))
            self.assertEqual(self.w.other.toPlainText(), "--reasoning-effort low")
            with self.assertRaises(ValueError):
                M.dflash_method(model, model)

    def test_prepare_rejects_damaged_cached_drafter(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "draft.gguf"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                I.download("repo", [(path.name, 3, "0" * 64)], path.parent, lambda _: None,
                           lambda: False, verify_existing=True)
            self.assertEqual(path.read_bytes(), b"bad")

    def test_qwen_drafter_needs_the_companion_config_and_enables_drafting(self):
        self.w.arch = "qwen4exp"
        self.w.rows["--no-draft"].set(True)
        self.w.rows["--window"].set("1")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            path.write_bytes(b"weights")
            self.w.set_draft(path)
            self.assertIsNone(self.w.rows["--draft-model"].get())
            path.with_name("config.json").write_text("{}")
            self.w.set_draft(path)
            self.assertEqual(self.w.rows["--draft-model"].get(), str(path))
            self.assertIsNone(self.w.rows["--window"].get())
            self.assertFalse(self.w.rows["--no-draft"].get())
            self.w.set_draft(None)
            self.assertIsNone(self.w.rows["--draft-model"].get())

    def test_tune_refuses_busy_server_and_restores_saved_model_afterwards(self):
        self.running()
        self.w.srv.update(health={"loaded": True}, answering=True)
        p = self.w.selected()[0]
        self.row.set("256")
        with mock.patch.object(QMessageBox, "information"), mock.patch.object(self.w, "stop_service") as stop, \
                mock.patch.object(M, "service", return_value=("inactive", None, [], None)), \
                mock.patch.object(self.w, "start") as start:
            self.assertFalse(self.w.prepare_tuning())
            stop.assert_not_called()
            self.w.srv["answering"] = False
            self.assertTrue(self.w.prepare_tuning())
            stop.assert_called_once()
            self.w.srv = {}
            self.w.restore_tuning()
            start.assert_called_once_with(path=p, saved=True)
            self.assertTrue(self.w.dirty())

    def test_poly_tune_keeps_user_flags_and_writes_only_temporary_profile(self):
        p, c = self.w.selected()
        before = p.read_bytes()
        self.w.rows["--max-context"].set("8192")
        self.w.rows["--draft-model"].set("local.safetensors")
        cfg = self.w.edited_config({"--draft-model": None, "--window": "4"})
        self.assertNotIn("--draft-model", cfg["args"])
        self.assertEqual(self.w.rows["--draft-model"].get(), "local.safetensors")
        self.assertEqual(M.parse_args(M.effective_args(cfg))[1]["--window"], "4")
        with tempfile.TemporaryDirectory() as tmp:
            seed = SANDBOX / "expert-profile.txt"
            seed.write_text("before")
            cfg["args"] += ["--expert-profile", str(seed)]
            cmd, cwd = M.tuning.launch(cfg, ROOT, Path(tmp), 19111)
            self.assertEqual(cwd, ROOT / "terminal")
            trial = json.loads(Path(cmd[cmd.index("--config") + 1]).read_text())
            self.assertEqual((trial["port"], trial["host"]), (19111, "127.0.0.1"))
            self.assertIn("8192", M.effective_args(trial))
            self.assertNotIn(str(seed), M.effective_args(trial))
            self.assertEqual((Path(tmp) / "experts.txt").read_text(), "before")
        self.assertEqual(p.read_bytes(), before)

    def test_qwen4_tune_previews_memory_settings_without_saving(self):
        self.running()
        self.w.arch = "qwen4exp"
        path = self.w.selected()[0]
        before = path.read_bytes()
        self.w.rows["--max-context"].set("8192")
        self.w.rows["--vram-reserve-mib"].set("1536")
        self.w.rows["--pool-uncached"].set(True)
        seen = {}

        def preview(dialog):
            for i, (_, edits, cfg) in enumerate(dialog.plans):
                flags = M.parse_args(M.effective_args(cfg))[1]
                self.assertEqual(flags["--max-context"], "8192")
                if "--ram-experts-mib" in flags:
                    case = flags["--ram-experts-mib"], "--pool-uncached" in flags, flags["--vram-reserve-mib"]
                    self.assertNotIn(case, seen)
                    seen[case] = i
            dialog.best = seen["8192", False, "1536"]
            return QDialog.DialogCode.Accepted

        with mock.patch.object(M.tuning.sys, "platform", "linux"), mock.patch.object(M.tuning.TuneDialog, "exec", preview):
            self.w.tune()
        self.assertEqual(set(seen), {("8192", False, "1536"), ("6144", True, "1536"),
                                     ("8192", True, "1536"), ("10240", True, "1536"),
                                     ("8192", True, "768"), ("8192", True, "1024")})
        self.assertEqual(self.w.rows["--ram-experts-mib"].get(), "8192")
        self.assertIsNone(self.w.rows["--pool-uncached"].get())
        self.assertEqual(path.read_bytes(), before)

    def test_memory_trials_respect_support_and_skip_low_ram(self):
        flags = {"--ram-experts-mib", "--pool-uncached", "--vram-reserve-mib"}
        cases = [({"--lock-experts": True}, "qwen4exp"), ({}, "other"), ({"--gpu-layers": "auto"}, "qwen4exp")]
        for values, arch in cases:
            self.assertEqual(list(M.tuning.candidates(values, flags, 8, arch)), [("Current settings", {})])
        with mock.patch.object(M.tuning.sys, "platform", "win32"):
            self.assertFalse(any("--pool-uncached" in e for _, e in M.tuning.candidates({}, flags, 8, "qwen4exp")))
        plans = [("Large pool", {"--ram-experts-mib": "10240"}, {})]
        dialog = M.tuning.TuneDialog(self.w, ROOT, plans, "")
        self.addCleanup(dialog.deleteLater)
        with mock.patch.object(M.psutil, "virtual_memory", return_value=mock.Mock(available=13 * 1024**3)), \
                mock.patch.object(dialog.trials, "measure") as measure:
            dialog.compare()
            measure.assert_not_called()
        self.assertIn("Skipped", dialog.table.topLevelItem(0).text(4))

    def test_tune_uses_medians_and_skips_failed_trials(self):
        plans = [("Current", {}, {}), ("Failed", {}, {}), ("Faster", {}, {})]
        dialog = M.tuning.TuneDialog(self.w, ROOT, plans, "")
        self.addCleanup(dialog.deleteLater)
        dialog.record(0, ([(90, v) for v in (1, 5, 200)], 0, 0))
        dialog.record(1, ValueError("load failed"))
        dialog.record(2, ([(80, v) for v in (9, 8, 7)], 100, 75))
        with mock.patch.object(self.w, "restore_tuning"):
            dialog.finished_trials(None)
        self.assertEqual(dialog.best, 2)
        self.assertEqual(dialog.table.currentItem().text(2), "8.0")
        self.assertEqual(dialog.table.currentItem().text(3), "75/100")
        self.assertTrue(dialog.run.isEnabled())

    def test_benchmark_history_keeps_completed_runs_and_edits(self):
        self.record_benchmark("Baseline")

        def annotate(dialog):
            name, note = dialog.findChildren(QLineEdit)
            name.setText("First")
            note.setText("Fans off")
            return QDialog.DialogCode.Accepted

        reopened = M.Benchmarks(self.w)
        reopened.results.setCurrentItem(reopened.results.currentItem().child(0).child(0))
        with mock.patch.object(QDialog, "exec", annotate):
            reopened.edit_result()
        restored = M.Benchmarks(self.w)
        restored.copy.click()
        text = app.clipboard().text()
        self.assertIn("Baseline  ·  test", text)
        self.assertIn("Cold start", text)
        self.assertIn("Short · 512 (1)\t100.0\t10.0", text)
        self.assertIn("Run 1  ·  First  ·  Fans off\t100.0\t10.0", text)

    def test_delete_only_the_confirmed_benchmark(self):
        page = self.record_benchmark("Remove")
        self.assertFalse(page.delete.isEnabled())
        page.finish("Cancelled")
        self.assertTrue(page.delete.isEnabled())
        self.record_benchmark("Keep")
        old = page.results.topLevelItem(1)
        page.results.setCurrentItem(old.child(0).child(0))
        self.answers[:] = [No, Yes]
        page.delete.click()
        self.assertEqual(M.Benchmarks(self.w).results.topLevelItemCount(), 2)
        page.delete.click()
        self.assertEqual(page.results.topLevelItemCount(), 1)
        self.assertFalse(page.delete.isEnabled())
        restored = M.Benchmarks(self.w)
        self.assertEqual(restored.results.topLevelItemCount(), 1)
        self.assertIn("Keep", restored.results.currentItem().text(0))
        restored.delete.click()
        self.assertFalse(any(b.isEnabled() for b in (restored.delete, restored.edit, restored.copy)))
        self.assertEqual(M.Benchmarks(self.w).results.topLevelItemCount(), 0)

    def test_edit_during_setup_run_survives_and_saves_after(self):
        self.assertTrue(self.w.before_setup())
        self.w.proc = object()                          # a setup run
        self.row.set("2048")
        self.w.update_buttons()
        self.assertTrue(self.w.dirty())
        self.assertFalse(self.w.save_btn.isEnabled())
        self.w.proc = None
        self.w.refresh_models()                         # what the end of the run does
        self.assertEqual(self.row.get(), "2048")
        self.assertTrue(self.w.save_btn.isEnabled())

    def test_refresh_keeps_edits_on_top_of_changes_on_disk(self):
        self.row.set("2048")
        p, c = self.w.selected()
        threads = self.w.rows["--threads"]
        value = "2" if threads.t["default"] == "3" else "3"
        p.write_text(json.dumps({**c, "args": c["args"] + ["--threads", value]}))
        self.w.refresh_models()
        self.assertEqual((self.row.get(), threads.get()), ("2048", value))
        self.w.save()
        args = json.loads(p.read_text())["args"]
        self.assertEqual(args[args.index("--threads") + 1], value)

    def test_restart_with_unsaved_changes_starts_once(self):
        self.running()
        self.row.set("4096")
        self.answers[:] = [Save, Yes]
        self.w.start()
        self.assertEqual(len(self.starts), 1)
        self.assertIn("4096", json.loads(self.w.selected()[0].read_text())["args"])

    def test_preset_round_trip_into_settings(self):
        self.row.set("2048")
        self.w.rows["sampling:temperature"].set("0.6")
        self.w.rows["--kv-whole"].set(True)
        f = M.PRESETS / "mine.json"
        with mock.patch.object(M.QFileDialog, "getSaveFileName", lambda *a, **k: (str(f.with_suffix("")), "")):
            self.w.save_preset()
        self.assertEqual(json.loads(f.read_text())["settings"],
                         {"--prompt-batch": "2048", "sampling:temperature": "0.6", "--kv-whole": True, "cfg:port": "19999"})
        self.w.select_model(0, force=True)
        self.w.rows["--threads"].set("3")                # not in the preset: back to default on load
        data = json.loads(f.read_text())
        data["settings"].update({"--loop-passes": 2, "--nonsense": "1", "cfg:fit_max_tokens": False})
        f.write_text(json.dumps(data))
        told = []
        with mock.patch.object(M.QFileDialog, "getOpenFileName", lambda *a, **k: (str(f), "")), \
                mock.patch.object(QMessageBox, "information", lambda *a, **k: told.append(a[2])):
            self.w.load_preset()
        self.assertEqual([self.w.rows[k].get() for k in ("--prompt-batch", "--threads", "--loop-passes", "cfg:fit_max_tokens")],
                         ["2048", None, None, "off"])
        self.assertIn("--nonsense", told[0])
        self.assertIn("Loop passes", told[0])
        self.assertTrue(self.w.save())
        c = json.loads(self.w.selected()[0].read_text())
        self.assertEqual((c["sampling"]["temperature"], c["fit_max_tokens"]), (0.6, False))
        self.assertIn("--kv-whole", c["args"])

    def load(self, settings, **extra):
        f = M.PRESETS / "hand.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"settings": settings, **extra}))
        told = []
        with mock.patch.object(M.QFileDialog, "getOpenFileName", lambda *a, **k: (str(f), "")), \
                mock.patch.object(QMessageBox, "information", lambda *a, **k: told.append(a[2])):
            self.w.load_preset()
        return told[0] if told else ""

    def other_model(self, c):
        p = ROOT / "terminal" / "strata-zz.json"
        p.write_text(json.dumps(c))
        self.addCleanup(p.unlink)
        self.w.refresh_models()
        self.w.choose_config(p)
        self.assertEqual(self.w.selected()[0], p)
        return p

    def test_preset_bad_values_are_named_not_loaded(self):
        told = self.load({"--prompt-batch": "lots", "--threads": "many", "--kv-whole": "on", "cfg:host": "1.2.3.4",
                          "sampling:top_k": 1.5, "--lock-experts": False})
        rows = self.w.rows
        self.assertEqual([rows[k].get() for k in ("--prompt-batch", "--threads", "--kv-whole", "cfg:host",
                                                  "sampling:top_k", "--lock-experts")], [None] * 6)
        for label in ("Prompt batch size", "CPU threads", "Reserve full context at load", "Listen on", "Top K"):
            self.assertIn(label, told)
        self.assertNotIn("Lock model in RAM", told)          # false = off = the default

    def test_preset_never_holds_or_changes_the_api_key(self):
        self.w.rows["cfg:api_key"].set("secret")
        f = M.PRESETS / "k.json"
        with mock.patch.object(M.QFileDialog, "getSaveFileName", lambda *a, **k: (str(f), "")):
            self.w.save_preset()
        self.assertNotIn("secret", f.read_text())
        self.assertIn("API key", self.load({"cfg:api_key": "other"}))
        self.assertEqual(self.w.rows["cfg:api_key"].get(), "secret")

    def test_preset_adds_no_engine_flags_to_another_engine(self):
        self.other_model({"exe": "/usr/bin/llama-server", "args": ["-m", "x.gguf"], "port": 19998})
        told = self.load({"--kv-whole": True, "sampling:temperature": "0.5"}, other_flags="--foo")
        self.assertIn("Reserve full context at load", told)
        self.w.save()
        c = json.loads(self.w.selected()[0].read_text())
        self.assertEqual((c["args"], c["sampling"]), (["-m", "x.gguf"], {"temperature": 0.5}))

    def test_one_models_list_value_is_not_offered_for_the_next(self):
        p, c = self.w.selected()
        self.other_model({**c, "host": "10.0.0.5"})
        self.assertEqual(self.w.rows["cfg:host"].get(), "10.0.0.5")
        self.assertEqual(self.w.models.count(), 1)
        self.w.choose_config(p)
        self.assertLess(self.w.rows["cfg:host"].w.findText("10.0.0.5"), 0)

    def test_same_weights_different_contexts(self):
        first, c = self.w.selected()
        original = first.read_bytes()
        second = self.other_model({**c, "args": c["args"] + ["--max-context", "128000"]})
        self.assertEqual((self.w.models.count(), self.w.profile.count()), (1, 2))
        self.assertTrue(self.w.add_runtime.isHidden())  # Empty GGUF, no readable architecture.
        self.assertEqual(self.w.profile.currentText(), "PolyStrata · 128,000 tokens")
        self.row.set("2048")
        self.answers[:] = [No]
        self.w.choose_config(first)
        self.assertEqual(self.w.profile.currentData(), second)
        self.assertTrue(self.w.save())
        self.assertEqual(original, first.read_bytes())
        self.assertEqual(M.by_flag(json.loads(second.read_text())["args"])["--prompt-batch"][-1], "2048")

    def test_switch_model_only_when_a_model_is_running(self):
        self.running()
        self.w.srv["loaded"] = ROOT / "terminal" / "strata-other.json"
        self.w.update_buttons()
        self.assertEqual(self.w.start_btn.text(), "Switch model")
        self.w.srv.update(running=None, health={"loaded": False})
        self.w.update_buttons()
        self.assertFalse(self.w.start_btn.isHidden())
        self.assertEqual(self.w.start_btn.text(), "Start")

    def test_running_model_shows_restart_until_restarted(self):
        self.assertFalse(self.w.start_btn.isHidden())
        self.assertTrue(self.w.stop_btn.isHidden())
        self.running()
        self.w.srv["since"] = time.time() + 5           # started after the config was last written
        self.w.update_buttons()
        self.assertTrue(self.w.start_btn.isHidden())
        self.assertFalse(self.w.stop_btn.isHidden())
        self.assertTrue(self.w.restart_box.isHidden())
        self.row.set("3333")
        self.assertFalse(self.w.restart_box.isHidden())
        self.assertEqual(self.w.restart_btn.text(), "Save and restart")
        self.w.srv["since"] = time.time() - 5
        self.assertTrue(self.w.save())                  # no question: the banner says it
        self.assertEqual(self.w.restart_btn.text(), "Restart now")
        self.assertFalse(self.w.restart_box.isHidden())
        self.w.restart_btn.click()
        self.assertEqual(len(self.starts), 1)

    def test_save_and_restart_saves_then_starts(self):
        self.running()
        self.w.srv["since"] = time.time() + 5
        self.row.set("3333")
        self.w.restart_btn.click()
        self.assertEqual(len(self.starts), 1)
        self.assertIn("3333", json.loads(self.w.selected()[0].read_text())["args"])
        self.assertFalse(self.w.dirty())

    def test_no_restart_banner_for_a_model_that_is_not_running(self):
        self.running()
        self.w.srv.update(loaded=None, since=time.time() - 5)
        self.row.set("3333")
        self.assertTrue(self.w.restart_box.isHidden())

    def test_declined_save_does_not_start(self):
        self.w.rows["cfg:host"].set("::")
        self.answers[:] = [Save, No]                    # save, then no to "anyone on your network"
        self.w.start()
        self.assertEqual(self.starts, [])
        self.assertNotIn("host", json.loads(self.w.selected()[0].read_text()))

    def test_community_download_stops_model_only_before_setup(self):
        order = []
        run = I.SetupRun(self.w.setup_log)
        with mock.patch.object(I, "download", lambda *a, **k: order.append("download")), \
                mock.patch.object(I.SetupRun, "start", lambda *a, **k: order.append("setup")):
            run.fetch("o/r", [], SANDBOX, ROOT, ["--yes"], before=lambda: order.append("stop"))
            end = time.monotonic() + 5
            while len(order) < 3 and time.monotonic() < end:
                app.processEvents()
        self.assertEqual(order, ["download", "stop", "setup"])

    def test_stop_keeps_window_drawn_but_not_clickable(self):
        seen = []
        real_popen = subprocess.Popen
        with mock.patch.object(M, "service", lambda: ("active", None, [])), \
                mock.patch.object(M.subprocess, "Popen", lambda cmd, **k: real_popen(["sleep", "0.3"])), \
                mock.patch.object(QApplication, "processEvents", lambda *a: seen.append(self.w.isEnabled())):
            self.w.stop_service()
        self.assertTrue(seen and not any(seen))
        self.assertTrue(self.w.isEnabled())

    def test_vision_tables_retry_after_failure(self):
        term = SANDBOX / "vt"
        term.mkdir()
        (term / "setup.py").write_text("raise SystemExit(1)\n")
        self.assertIsNone(M.vision_tables(str(term)))
        (term / "setup.py").write_text("FAMILIES = {}\nVISION = {}\nPOLY_VISION_GPU_GB = 8\nVISION_THREADS_CAP = 4\n")
        os.utime(term / "setup.py", (1, 1))
        self.assertEqual(M.vision_tables(str(term))["gpu_gb"], 8)

    def test_nano_keeps_working_memory_settings(self):
        self.w.arch = "nemochonk"
        rows = self.w.rows
        sizes = {"--prompt-batch": "128", "--vram-reserve-mib": "2560"}
        for key, value in sizes.items():
            rows[key].set(value)
            self.assertFalse(rows[key].off_rec())
            self.assertTrue(rows[key].rec_btn.isHidden())
        cfg = self.w.edited_config()
        self.assertEqual({k: M.polystrata.settings(cfg)[0][k] for k in sizes}, sizes)
        self.w.arch = "qwen4exp"
        self.w.update_recommendations()
        self.assertTrue(all(rows[k].off_rec() for k in sizes))

    def test_nano_cache_modes_follow_the_installed_engine(self):
        self.w.arch = "nemochonk"
        rows = self.w.rows
        keys = ("--kv", "--basinkv", "--basinkv-hot-quant", "--basinkv-qsa", "--basinkv-pool-mib")
        ctx = {"arch": self.w.arch, "sm": 8.9, "engine_flags": set(keys)}
        for key in keys:
            rows[key].apply(ctx)
        self.assertFalse(rows["--basinkv"].fits)
        self.assertEqual(rows["--kv"].w.findText("q8_0"), -1)
        ctx["engine_flags"].update(("nano-q8", "nano-basin"))
        for key in keys:
            rows[key].apply(ctx)
        self.assertTrue(rows["--basinkv"].fits)
        self.assertTrue(rows["--basinkv-pool-mib"].fits)
        self.assertFalse(rows["--basinkv-hot-quant"].fits)
        self.assertFalse(rows["--basinkv-qsa"].fits)
        kv = rows["--kv"]
        self.assertGreater(kv.w.findText("q8_0"), 0)
        self.assertFalse(kv.off_rec())
        kv.set("q8_0")
        self.assertIn("q8_0", M.effective_args(self.w.edited_config()))
        rows["--basinkv"].set(True)
        self.assertIsNone(self.w.edited_config())
        kv.use_recommended()
        self.assertIn("--basinkv", M.effective_args(self.w.edited_config()))
        for key, value in (("--basinkv-hot-quant", "q8_0"), ("--basinkv-qsa", True)):
            self.assertIsNone(self.w.edited_config({key: value}))

    def test_effort_position_tracks_server_support(self):
        row = self.w.rows["cfg:effort_position"]
        with mock.patch.object(Path, "read_bytes", return_value=b"def _is_qwen4_effort_config("):
            ctx = M.context(None)
        row.apply(dict(ctx, arch="qwen4exp"))
        self.assertEqual(row.t["default"], "start")
        self.assertEqual(row.w.findText("end"), -1)
        row.set("end")
        self.assertEqual(row.get(), "end")  # preserve an existing profile
        row.apply(dict(ctx, arch="nemochonk"))
        self.assertGreater(row.w.findText("end"), 0)
        self.assertEqual(row.t["default"], "start")
        row.apply({"arch": "qwen4exp", "server_keys": {"cfg:qwen4_same_prefix"}})
        self.assertGreater(row.w.findText("end"), 0)
        row.apply({"arch": "qwen4exp", "auto_effort": True})
        self.assertEqual(row.t["default"], "end")

    def test_saved_prompt_binding_needs_matching_server_and_engine(self):
        key = "cfg:shared_prefix_bind"
        row = self.w.rows[key]
        ctx = {"server_keys": {key}, "engine_flags": {"shared-prefix-bind"}}
        for missing in ({"server_keys": set()}, {"engine_flags": set()}, {"prefix_bind_override": True}):
            row.apply(ctx | missing)
            self.assertFalse(row.fits)
        row.apply(ctx)
        self.assertTrue(row.fits)
        self.w.rows["--shared-prefix-mib"].set("64")
        self.w.rows["--shared-prefix-dir"].set(str(SANDBOX / "cache"))
        row.set("auto")
        cfg = self.w.edited_config()
        self.assertEqual(cfg["shared_prefix_bind"], "auto")
        self.assertEqual(M.polystrata.settings(cfg)[0][key], "auto")
        values, other = M.polystrata.settings(cfg)
        reset = M.polystrata.updated(cfg, values | {key: None}, other, values, None)
        self.assertNotIn("shared_prefix_bind", reset)

    def test_qwen4_nvfp4_needs_matching_gpu_and_engine(self):
        row = self.w.rows["--kv"]

        def offered(platform, sm, support, arch="qwen4exp"):
            help_text = f"--model FILE\n  --dmtp-weights nvfp4\n  --kv fmt  fp16, {support}"
            with mock.patch.object(sys, "platform", platform), mock.patch.object(M, "run_engine_help", return_value=help_text):
                flags = M.engine_flags.__wrapped__("{}", None)
                row.apply({"arch": arch, "sm": sm, "engine_flags": flags})
                return row.w.findText("nvfp4") > 0

        cuda = "nvfp4 (alias fp4, Qwen4 on CUDA SM80+)"
        metal = "nvfp4 (alias fp4, Qwen4 on CUDA SM80+ and Apple Silicon Metal)"
        self.assertTrue(offered("darwin", None, metal))
        self.assertFalse(offered("darwin", None, cuda))
        self.assertFalse(offered("darwin", None, metal, "qwen35moe"))
        self.assertTrue(offered("linux", 8.0, cuda))
        self.assertFalse(offered("linux", 7.5, metal))
        self.assertFalse(offered("linux", None, metal))
        self.assertFalse(offered("linux", 8.9, "q8_0"))

    def test_llama_all_gpu_layers_round_trip(self):
        gguf = SANDBOX / "gpu-layers.gguf"
        gguf.touch()
        with mock.patch.object(llamacpp, "executable", return_value=sys.executable):
            profile = llamacpp.register(gguf)
            self.addCleanup(profile.unlink, missing_ok=True)
            self.w.refresh_models()
            self.w.choose_config(profile)
            row = self.w.rows["--gpu-layers"]
            QTest.keyClicks(row.w, "all")
            self.assertTrue(row.w.hasAcceptableInput())
            self.assertTrue(self.w.save())
            self.w.refresh_models()
            self.w.choose_config(profile, force=True)
            self.assertEqual(row.get(), "all")
            cfg = json.loads(profile.read_text())
            self.assertIn(["--gpu-layers", "all"], llamacpp.groups(llamacpp.command(cfg)))
            row.reset_btn.click()
            self.assertIsNone(row.get())
            with self.assertRaises(ValueError):
                llamacpp.updated(cfg, {"--gpu-layers": "-2"}, [])
        for alias in ("-ngl", "--n-gpu-layers"):
            values, other = llamacpp.parse_llama_args(["--gpu-layers", "auto", alias, "all", "--verbose"])
            self.assertEqual((values, other), ({"--gpu-layers": "all"}, ["--verbose"]))

    def test_llamacpp_profile_registration_is_stable_and_separate(self):
        gguf = SANDBOX / "llama-test.gguf"
        gguf.touch()
        exe = SANDBOX / "llama-server"
        exe.touch()
        exe.chmod(0o755)
        with mock.patch.object(llamacpp, "executable", return_value=str(exe)):
            profile = llamacpp.register(gguf)
            self.addCleanup(profile.unlink, missing_ok=True)
            self.assertIn(SANDBOX, profile.parents)
            self.assertNotIn(ROOT, profile.parents)
            cfg = json.loads(profile.read_text())
            self.assertEqual(cfg["runtime"], "llama.cpp")
            self.assertEqual((cfg["exe"], cfg["port"], cfg["host"]), (str(exe), 8081, "127.0.0.1"))
            args = cfg["args"]
            self.assertEqual(args[:2], ["--model", str(gguf.resolve())])
            self.assertEqual(args[args.index("--ctx-size") + 1], "8192")
            self.assertEqual(args[args.index("--gpu-layers") + 1], "auto")
            alias = cfg["model_name"]
            self.assertTrue(alias)
            cfg["display_name"] = "My local model"
            args[args.index("--ctx-size") + 1] = "4096"
            args.extend(["--threads", "3"])
            profile.write_text(json.dumps(cfg))
            again = llamacpp.register(gguf)
            self.assertEqual(again, profile)
            saved = json.loads(profile.read_text())
            self.assertEqual(saved["model_name"], alias)
            self.assertEqual(saved["display_name"], "My local model")
            self.assertEqual(saved["args"][saved["args"].index("--ctx-size") + 1], "4096")
            self.assertEqual(saved["args"][saved["args"].index("--threads") + 1], "3")
            poly = M.configs()
            self.assertNotIn(profile, [p for p, _ in poly])
            self.assertTrue(all(c.get("runtime") != "llama.cpp" for _, c in poly))

    @mock.patch.object(M, "port_in_use", lambda port: False)
    def test_llamacpp_launch_command_uses_alias_port_model_and_localhost(self):
        gguf = SANDBOX / "llama-launch.gguf"
        gguf.touch()
        exe = SANDBOX / "llama-launch-server"
        exe.touch()
        exe.chmod(0o755)
        with mock.patch.object(llamacpp, "executable", return_value=str(exe)):
            profile = llamacpp.register(gguf)
            self.addCleanup(profile.unlink, missing_ok=True)
            cfg = json.loads(profile.read_text())
            self.w.refresh_models()
            self.w.choose_config(profile)
            self.assertEqual(self.w.selected()[0], profile)
            self.w.start()
        self.assertEqual(len(self.starts), 1)
        cmd = [str(x) for x in self.starts[0]]
        for flag in ("--model", "--alias", "--port", "--host", "--metrics"):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("--model") + 1], str(gguf.resolve()))
        self.assertEqual(cmd[cmd.index("--alias") + 1], cfg["model_name"])
        self.assertEqual(cmd[cmd.index("--port") + 1], "8081")
        self.assertIn(cmd[cmd.index("--host") + 1], ("127.0.0.1", "localhost"))
        self.assertNotIn("0.0.0.0", cmd)

    def test_featured_download_without_polystrata_only_uses_complete_model_shards(self):
        d = self.w.discover
        d.ps_installed = False
        d.background.run = lambda fn, then: None
        d.loaded({"cards": []}, True)
        d.families.setCurrentRow(1)
        repo = next(iter(I.FEATURED))
        files = ["Model-Q4_K_M-00001-of-00002.gguf", "Model-Q4_K_M-00002-of-00002.gguf",
                 "Model-Q8_0-00001-of-00002.gguf", "mmproj-f16.gguf", "mtp-Q4_K_M.gguf"]
        d.show_variants(repo, d.info, {"siblings": [{"rfilename": f, "size": 1000} for f in files]})
        self.assertEqual(d.sizes.topLevelItemCount(), 1)
        self.assertEqual([f[0] for f in d.selected()["files"]], files[:2])
        self.assertEqual(d.runtime.currentData(), "llama.cpp")

    @mock.patch.object(M.strata, "executable", return_value=sys.executable)
    @mock.patch.object(llamacpp, "executable", return_value="")
    def test_strata_only_download_registers_main_file(self, _llama, _strata):
        d = self.w.discover
        d.ps_installed = False
        d.background.run = lambda fn, then: None
        d.loaded({"cards": []}, True)
        d.families.setCurrentRow(1)
        repo = next(iter(I.FEATURED))
        d.show_variants(repo, d.info, {"siblings": [{"rfilename": name, "size": 1000}
                                                   for name in ("Test-Q4_K_M.gguf", "mmproj-f16.gguf")]})
        self.assertEqual(d.runtime.currentText(), "Strata")
        self.assertEqual(d.download.text(), "Download with Strata")
        self.assertTrue(d.download.isEnabled())
        with mock.patch.object(d, "start_run") as start, mock.patch.object(M.strata, "register") as register:
            d.install()
            run = mock.Mock()
            start.call_args.args[2](run)
            self.assertEqual(len(run.fetch.call_args.args[1]), 1)
            run.fetch.call_args.kwargs["complete"]()
            self.assertEqual(register.call_args.args[0].name, "Test-Q4_K_M.gguf")

    def test_download_sections_remember_folds_and_reveal_search_matches(self):
        d = self.w.discover
        self.addCleanup(d.settings.remove, "collapsedDownloads")
        d.background.run = lambda fn, then: None
        items = d.families
        items.setCurrentRow(1)
        items.itemWidget(items.item(0)).click()
        self.assertTrue(items.item(1).isHidden())
        self.assertIsNone(items.currentItem())
        self.assertTrue(I.Discover(self.w).families.item(1).isHidden())
        d.search.setText("Muse")
        d.search_timer.stop()
        self.assertFalse(items.item(1).isHidden())
        d.background.run = lambda fn, then: then([{"id": "owner/Muse-GGUF"}])
        d.search_hub()
        items.itemWidget(items.item(d.hub_end - 2)).click()
        self.assertTrue(items.item(d.hub_end - 1).isHidden())
        self.assertTrue(d.search_status.isHidden())
        self.assertFalse(items.item(1).isHidden())
        d.search.clear()
        self.assertTrue(items.item(1).isHidden())

    @mock.patch.object(M.strata, "executable", return_value="/test/bin/strata")
    def test_strata_catalog_is_independent_of_polystrata_and_search(self, exe):
        d = self.w.discover
        self.addCleanup(d.settings.remove, "collapsedDownloads")
        d.background.run = lambda fn, then: None
        size = dict(model="Q4", download_gb=11, installed=False, on_this_pc="fits")
        family = dict(family="swift", title="Swift", experimental=False, sizes=[size])
        d.loaded({"families": [family]}, False)
        d.show_family("swift", "Q4")
        poly = d.selected()
        d.strata_exe = exe.return_value
        cat = dict(families=[dict(family, sizes=[size, dict(size, model="Q8", download_gb=22)])],
                   data_dir=str(SANDBOX), recommendation=dict(family="swift", model="Q8", why="Good fit"))
        d.strata_loaded(None, cat)
        self.assertEqual(d.selected(), poly)
        d.families.setCurrentRow(d.hub_end + 1)
        self.assertEqual(d.selected()["model"], "Q8")
        self.assertEqual(d.sizes.currentItem().text(4), "Strata")
        self.assertFalse(d.why_btn.isHidden())
        self.assertIn("Strata recommends", d.why_btn.text())
        self.assertTrue(d.opts.isHidden())
        d.sizes.setCurrentItem(d.sizes.topLevelItem(0))
        self.assertNotEqual(d.key_of(d.selected()), d.key_of(poly))
        d.loaded(OSError("offline"), False)
        self.assertEqual(d.download.text(), "Download with Strata")
        with mock.patch.object(d, "start_run") as start:
            d.download.click()
            run = mock.Mock()
            start.call_args.args[2](run)
            run.install_strata.assert_called_once_with(exe.return_value, "swift", "Q4", SANDBOX)
        d.families.itemWidget(d.families.item(d.hub_end)).click()
        d.strata_loaded(None, cat)
        self.assertTrue(d.families.item(d.hub_end + 1).isHidden())
        d.search.setText("Q8")
        d.search_timer.stop()
        self.assertFalse(d.families.item(d.hub_end + 1).isHidden())

    def test_strata_installer_registers_the_official_build_and_checks_its_plan(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(M.strata, "profiles_dir", return_value=Path(tmp)):
            model, config = Path(tmp) / "Mini.strata", Path(tmp) / "run.json"
            model.touch()
            config.write_text(json.dumps({"args": ["--native", str(model)]}))
            run = I.SetupRun(self.w.setup_log)
            with mock.patch.object(I, "start_group") as start:
                run.install_strata("strata", "inkling-2-mini", "SQ-10", Path(tmp))
                args = start.call_args.args[2]
                self.assertEqual(args[:2], ["install", "--"])
                self.assertIn("--no-start", args)
                self.assertEqual(args[args.index("--data-dir") + 1], tmp)
            run.handle({"event": "done", "run_config": str(config)})
            run.ended(0, None)
            path, c = M.strata.configs()[0]
            self.assertEqual(path, run.config)
            self.assertEqual(M.model_path(c), str(model))
            cmd = M.strata.command(c)
            self.assertEqual(cmd[cmd.index("--model") + 1], "SQ-10")
            self.assertNotIn("--model-path", cmd)
            plan = dict(settings=dict(family="inkling-2-mini", model="SQ-10", access="local", port=8082),
                        profile="launch-" + c["preset"], download={})
            with mock.patch.object(M.strata, "run", return_value={"plan": plan}):
                self.assertFalse(M.strata.plan(c))
                plan["settings"]["model"] = "SQ-20"
                with self.assertRaisesRegex(ValueError, "different model"):
                    M.strata.plan(c)

    def test_catalog_does_not_replace_a_hugging_face_selection_or_hide_its_repo(self):
        d = self.w.discover
        d.background.run = lambda fn, then: None
        d.search.setText("Example")
        d.search_timer.stop()
        repo = "owner/Example-GGUF"
        def finish_search(fn, then):
            then([{"id": repo}])
        d.background.run = finish_search
        d.search_hub()
        d.background.run = lambda fn, then: None
        d.families.setCurrentRow(d.hub_end - 1)
        d.show_variants(repo, d.info, {"siblings": [{"rfilename": f"Example-{q}.gguf", "size": 1000}
                                                   for q in ("Q4_K_M", "Q8_0")]})
        d.runtime.setCurrentIndex(d.runtime.findData("llama.cpp"))
        d.sizes.setCurrentItem(d.sizes.topLevelItem(1))
        family = {"family": "example", "title": "Example", "experimental": False,
                  "sizes": [{"model": "Q4", "repo": repo, "installed": False, "on_this_pc": "fits"}]}
        d.loaded({"families": [family], "recommendation": {"family": "example", "model": "Q4"}}, False)
        self.assertEqual(d.selected()["repo"], repo)
        self.assertEqual(d.selected()["model"], "Q8_0")
        self.assertEqual(d.runtime.currentData(), "llama.cpp")
        self.assertTrue(d.why_btn.isHidden())
        d.search.clear()
        self.assertIsNone(d.selected())
        self.assertEqual(d.families.item(1).text(), next(iter(I.FEATURED.values())))

    def test_app_check_shows_changes_before_install_and_can_retry(self):
        w = self.w
        w.channel.setCurrentIndex(1)
        w.app_version = "v1.0.0"
        with mock.patch.object(w, "run") as run:
            w.show_updates(OSError())
            self.assertTrue(w.update_btn.isHidden())
            self.assertIn("Couldn’t check", w.app_status.text())
            with mock.patch.object(w.background, "run") as check:
                w.check_updates()
                self.assertFalse(w.app_check_btn.isEnabled())
                self.assertTrue(w.check_btn.isEnabled())
                check.call_args.args[1]("v1.0.0")
                check.call_args.args[1](("Update available", "First change\nSecond change"))
            self.assertTrue(w.update_btn.isEnabled())
            self.assertFalse(w.update_btn.isHidden())
            self.assertEqual(w.changes.toPlainText(), "First change\nSecond change")
            w.show_updates(("Up to date", ""))
            self.assertTrue(w.update_btn.isHidden())
            self.assertTrue(w.changes.isHidden())
            self.assertNotIn("Update available", w.studio_btn.text())
            run.assert_not_called()

    def test_failed_to_start_updater_releases_controls(self):
        w = self.w
        after = mock.Mock()
        w.run(str(SANDBOX / "missing-git"), [], "Update PolyStudio", refresh=False, then=after)
        for _ in range(100):
            if not w.proc:
                break
            QTest.qWait(10)
        after.assert_called_once_with(-1)
        self.assertFalse(w.busy())
        self.assertTrue(w.app_check_btn.isEnabled())

    def test_releases_are_default_and_install_without_a_browser_or_git(self):
        w = self.w
        self.assertEqual(w.channel.currentText(), "Releases")
        asset = {"name": "PolyStudio-Linux.tar.gz", "size": 20, "digest": "sha256:" + "a" * 64}
        release = {"tag_name": "v1.10.0", "assets": [asset], "body": "## Changes\n\n- **Faster** startup"}
        with mock.patch.object(M.updates, "github", return_value=release), mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(M.QDesktopServices, "openUrl") as opened, mock.patch.object(w, "run") as run:
            w.app_version = "v1.9.9"
            w.show_updates(M.updates.studio_release(w.app_version))
            self.assertIn("Update available", w.studio_btn.text())
            w.studio_btn.click()
            self.assertTrue(w.studio_dialog.isVisible())
            self.assertTrue(w.update_btn.isVisible())
            self.assertFalse(w.changes.isHidden())
            self.assertIn("Release notes · v1.10.0", w.changes.toPlainText())
            self.assertIn("Faster startup", w.changes.toPlainText())
            self.assertTrue(w.changes.textCursor().atStart())
            with mock.patch.object(w, "download_studio") as download:
                w.update_btn.click()
                download.assert_called_once_with("v1.10.0", asset)
            opened.assert_not_called()
            run.assert_not_called()
            w.show_updates(M.updates.studio_release("v1.10.0-2-g123abcd"))
            self.assertTrue(w.update_btn.isHidden())
            self.assertTrue(w.changes.isHidden())
            self.assertEqual(w.changes.toPlainText(), "")

    def test_studio_skips_unpublished_or_unverifiable_updates(self):
        asset = {"name": "PolyStudio-Linux.tar.gz", "size": 20, "digest": "sha256:" + "a" * 64}
        release = {"tag_name": "v1.1.0", "assets": [asset]}
        with mock.patch.object(sys, "platform", "linux"), mock.patch.object(M.updates, "github") as github:
            for flag in ("draft", "prerelease"):
                github.return_value = {**release, flag: True}
                self.assertIsNone(M.updates.studio_release("v1.0.0")[1])
            for digest in (None, "sha256:abc"):
                github.return_value = {**release, "assets": [{**asset, "digest": digest}]}
                self.assertIsNone(M.updates.studio_release("v1.0.0")[1])

    def test_tagged_checkout_offers_only_fast_forward_releases(self):
        w = self.w
        git = M.updates.git
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(M.updates, "STUDIO_GIT", folder), \
                mock.patch.object(M.updates, "github", return_value={"tag_name": "v1.1.0"}), \
                mock.patch.object(w, "run") as run:
            checkout = Path(folder)
            git(checkout, "init", "-q")
            for tag in ("v1.0.0", "v1.1.0"):
                git(checkout, "-c", "user.name=Studio", "-c", "user.email=test@example.org",
                    "commit", "--no-gpg-sign", "--allow-empty", "-m", tag)
                git(checkout, "tag", tag)
            git(checkout, "checkout", "v1.0.0")
            w.app_version = M.updates.version(checkout)
            w.show_updates(M.updates.studio_release(w.app_version, checkout))
            self.assertIn("No release notes published.", w.changes.toPlainText())
            w.update_btn.click()
            args = run.call_args.args[1]
            self.assertIn("--ff-only", args)
            self.assertEqual(args[-1], "refs/tags/v1.1.0:refs/tags/v1.1.0")

            git(checkout, "-c", "user.name=Studio", "-c", "user.email=test@example.org",
                "commit", "--no-gpg-sign", "--allow-empty", "-m", "Local work")
            w.app_version = M.updates.version(checkout)
            w.show_updates(M.updates.studio_release(w.app_version, checkout))
            self.assertIn("diverged from v1.1.0", w.app_status.text())
            self.assertTrue(w.update_btn.isHidden())
            self.assertIsNone(w.release)
            self.assertEqual(M.updates.version(checkout), w.app_version)

    def test_checkout_predating_the_first_tag_can_update_without_moving_on_check(self):
        git = M.updates.git
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(M.updates, "github", return_value={"tag_name": "v1.0.0"}), \
                mock.patch.object(M.updates, "STUDIO_GIT", folder):
            git(folder, "init", "-q")
            for message in ("initial", "release", "later"):
                git(folder, "-c", "user.name=Studio", "-c", "user.email=test@example.org",
                    "commit", "--no-gpg-sign", "--allow-empty", "-m", message)
            git(folder, "tag", "v1.0.0", "HEAD~1")
            checkout = Path(folder) / "old"
            git(folder, "clone", "--no-tags", folder, str(checkout))
            git(checkout, "checkout", "HEAD~2")
            installed = M.updates.version(checkout)
            _, release = M.updates.studio_release(installed, checkout)
            self.assertEqual(release[0], "v1.0.0")
            self.assertEqual(M.updates.version(checkout), installed)
            with mock.patch.object(M, "STUDIO", checkout), mock.patch.object(self.w, "run") as run:
                self.w.release = release
                self.w.update_studio()
                git(checkout, *run.call_args.args[1][2:])
            self.assertEqual(M.updates.version(checkout), "v1.0.0")

    def test_failed_release_launch_restores_old_files(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sys, "platform", "linux"):
            studio = Path(folder).resolve()
            staged = studio / "temp/PolyStudio"
            staged.mkdir(parents=True)
            (studio / "VERSION").write_text("v1.0.0")
            (staged / "VERSION").write_text("v1.1.0")
            (staged / "new.py").write_text("new")
            with mock.patch.object(subprocess, "Popen", side_effect=OSError("start failed")), self.assertRaises(OSError):
                M.updates.install_studio(studio, staged)
            self.assertEqual(M.updates.version(studio), "v1.0.0")
            self.assertFalse((studio / "new.py").exists())

    def test_declining_release_or_cancelling_edits_keeps_the_app_open(self):
        w = self.w
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(M, "STUDIO", Path(folder)), \
                mock.patch.object(w.background, "run") as worker, mock.patch.object(M.updates, "install_studio") as install:
            w.show()
            self.row.set("2048")
            for answer in ([No], [Yes, QMessageBox.StandardButton.Cancel]):
                self.answers[:] = answer
                w.download_studio("v1.1.0", {})
                self.assertTrue(w.busy())
                worker.call_args.args[1](Path(folder) / "staged")
                self.assertFalse(w.busy())
                self.assertTrue(w.isVisible() and w.dirty())
                self.assertFalse(list(Path(folder).iterdir()))
            install.assert_not_called()

    def test_studio_update_preserves_directory_with_same_name_as_package_file(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sys, "platform", "linux"):
            studio = Path(folder).resolve()
            staged = studio / "temp/PolyStudio"
            staged.mkdir(parents=True)
            (staged / "README.md").write_text("new")
            (studio / "README.md").mkdir()
            notes = studio / "README.md/notes"
            notes.write_text("keep")
            with mock.patch.object(subprocess, "Popen") as start, self.assertRaises(ValueError):
                M.updates.install_studio(studio, staged)
            start.assert_not_called()
            self.assertEqual(notes.read_text(), "keep")

    def test_llama_update_uses_numbered_build_for_this_platform(self):
        for text in ("version: 123 (abcdef)", "version: 1.2.0-dev (build 123, commit abcdef)"):
            with mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", text)):
                self.assertEqual(M.updates.llama_build("server"), 123)
        names = ["llama-b124-bin-ubuntu-cuda-13.5-x64.tar.gz", "llama-b124-bin-win-cpu-x64.zip",
                 "cudart-llama-b124-bin-ubuntu-cuda-13.5-x64.tar.gz", "llama-b124-bin-ubuntu-arm64.tar.gz"]
        release = {"tag_name": "b124", "assets": [{"name": n, "size": 20, "digest": "sha256:" + "a" * 64} for n in names]}
        with mock.patch.object(M.updates, "github", return_value=[{"tag_name": "v1.2.0"}, release]), \
                mock.patch.object(M.updates.platform, "machine", return_value="x86_64"), mock.patch.object(sys, "platform", "linux"):
            build, choices, titles = M.updates.llama_release()
        self.assertEqual((build, list(choices[124])), (124, ["CUDA 13.5"]))
        self.assertEqual(choices[124]["CUDA 13.5"]["cudart"]["name"], names[2])
        w = self.w
        with mock.patch.object(w.background, "run") as check, mock.patch.object(llamacpp, "executable", return_value="server"):
            for installed in (123, 124, 125):
                w.check_llama()
                check.call_args.args[1](installed)
                check.call_args.args[1]((build, choices, titles))
                self.assertEqual(w.llama_update.isHidden(), installed >= build)
                self.assertTrue(w.llama_changes.isHidden())
                self.assertTrue(w.llama_changes.button.isHidden())

    def test_windows_cuda_pairs_only_the_correct_verified_runtime(self):
        names = ["llama-b124-bin-win-cuda-13.5-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip",
                 "cudart-llama-bin-win-cuda-13.5-arm64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"]
        assets = [{"name": n, "size": 100, "digest": "sha256:" + "b" * 64} for n in names]
        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(M.updates.platform, "machine", return_value="AMD64"):
            self.assertEqual(M.updates.llama_packages(124, assets)["CUDA 13.5"]["cudart"], assets[1])
            assets[0]["digest"] = None
            self.assertFalse(M.updates.llama_packages(124, assets))

    def test_tested_llama_is_preselected_and_latest_warns_before_download(self):
        w = self.w
        tested = M.updates.TESTED_LLAMA
        latest = tested + 1
        choices = {b: {"CPU": {"size": 2000000}} for b in (tested, latest)}
        with mock.patch.object(w.background, "run") as worker, mock.patch.object(llamacpp, "executable", return_value=""), \
                mock.patch.object(M, "QInputDialog") as prompt:
            w.check_llama()
            worker.call_args.args[1]((latest, choices, {latest: "New feature"}))
            self.assertTrue(w.llama_changes.isHidden())
            self.assertEqual(w.llama_target.currentData(), tested)
            self.assertIn(f"b{latest}", w.llama_row.versions.text())
            prompt.return_value.exec.return_value = False
            w.llama_target.setCurrentIndex(1)
            w.llama_update.click()
            self.assertIn("hasn’t been tested", prompt.return_value.setLabelText.call_args.args[0])

    def test_llama_changes_follow_the_selected_download(self):
        w = self.w
        tested = M.updates.TESTED_LLAMA
        latest = tested + 2
        releases = [{"tag_name": f"b{v}", "name": f"b{v}", "assets": [1],
                     "body": f"<details open>\n\nFix <{v}>\n\n* detail\n</details>\n**Downloads**"}
                    for v in range(latest, tested - 2, -1)]
        releases[1]["name"] = "New sampler"
        with mock.patch.object(M.updates, "github", return_value=releases), \
                mock.patch.object(M.updates, "llama_packages", return_value={"CPU": {}}), \
                mock.patch.object(llamacpp, "executable", return_value="server"), mock.patch.object(w.background, "run") as worker:
            w.check_llama()
            worker.call_args.args[1](tested - 1)
            check, done = worker.call_args.args
            done(check())
            preview = w.llama_changes
            self.assertEqual(preview.changes, [(f"b{tested}", f"Fix <{tested}>")])
            self.assertTrue(preview.isHidden())
            self.assertFalse(preview.button.isHidden())
            self.assertEqual(preview.button.text(), "See changes")
            preview.button.click()
            self.assertFalse(preview.isHidden())
            self.assertTrue(preview.more.isHidden())
            w.llama_target.setCurrentIndex(1)
            self.assertIn("Untested nightly", w.llama_target.currentText())
            self.assertTrue(w.llama_row.status.isHidden())
            self.assertEqual(preview.changes[:2], [(f"b{latest}", f"Fix <{latest}>"), (f"b{latest-1}", "New sampler")])
            self.assertEqual(preview.shown, 3)
            w.llama_target.setCurrentIndex(0)
            self.assertEqual(preview.shown, 1)
            w.check_llama()
            self.assertTrue(preview.isHidden())
            self.assertTrue(preview.button.isHidden())

    def test_tested_build_outside_the_recent_nightlies_is_optional(self):
        tested = M.updates.TESTED_LLAMA
        latest = tested + 10

        def release(build):
            return {"tag_name": f"b{build}", "assets": [{"name": f"llama-b{build}-bin-ubuntu-x64.tar.gz",
                                                        "size": 20, "digest": "sha256:" + "a" * 64}]}

        with mock.patch.object(M.updates, "github") as github, mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(M.updates.platform, "machine", return_value="x86_64"):
            github.side_effect = [[release(latest)], release(tested)]
            self.assertEqual(list(M.updates.llama_release()[1]), [tested, latest])
            self.assertEqual(github.call_args.args[1], f"/tags/b{tested}")
            github.side_effect = [[release(latest)], OSError()]
            self.assertEqual(list(M.updates.llama_release()[1]), [latest])

    def test_partial_nightly_offers_only_a_newer_matching_download(self):
        w = self.w
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        server = Path(folder.name) / "llama-server"
        (server.parent / "libggml-cuda.so").write_bytes(b"libcudart.so.13")

        def release(build, backend):
            name = f"llama-b{build}-bin-ubuntu-{backend}-x64.tar.gz"
            return {"tag_name": f"b{build}", "assets": [{"name": name, "size": 20, "digest": "sha256:" + "a" * 64}]}

        ready = M.updates.TESTED_LLAMA + 10
        releases = [release(ready + 1, "cuda-12.8"), release(ready, "cuda-13.5")]
        with mock.patch.object(M.updates, "github", return_value=releases), mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(M.updates.platform, "machine", return_value="x86_64"), \
                mock.patch.object(llamacpp, "executable", return_value=str(server)), mock.patch.object(w.background, "run") as worker:
            for installed in (ready - 1, ready):
                w.check_llama()
                worker.call_args.args[1](installed)
                check, done = worker.call_args.args
                done(check())
                self.assertEqual(w.llama_update.isHidden(), installed == ready)
                self.assertEqual(w.llama_target.currentData(), ready if installed < ready else None)
                self.assertNotIn("manual", w.llama_row.status.text())
                self.assertEqual(f"→ b{ready}" in w.llama_row.status.text(), installed < ready)

    def test_poly_changes_stop_at_the_selected_branch_or_release(self):
        git = M.updates.git
        with tempfile.TemporaryDirectory() as folder:
            git(folder, "init", "-q")
            checkout = Path(folder) / "old"
            for i, subject in enumerate(("Installed", "Release", "Branch only")):
                git(folder, "-c", "user.name=Studio", "-c", "user.email=test@example.org",
                    "commit", "--no-gpg-sign", "--allow-empty", "-m", subject, "-m", "Details")
                if i < 2:
                    git(folder, "tag", f"v1.0.0-poly.{i}")
                if i == 0:
                    git(folder, "clone", folder, str(checkout))
            status, _, changes = M.updates.poly_status(checkout)
            self.assertEqual(status, git(checkout, "branch", "--show-current") + " · 2 new commits")
            self.assertEqual([title for _, title in changes], ["Branch only", "Release"])
            git(checkout, "checkout", "--detach", "v1.0.0-poly.0")
            summary, target, changes = M.updates.poly_status(checkout)
            self.assertEqual(target, "v1.0.0-poly.1")
            self.assertEqual(summary, "v1.0.0-poly.0 → v1.0.0-poly.1")
            self.assertEqual([title for _, title in changes], ["Release"])

    def test_runtimes_move_between_groups_and_keep_details_collapsed(self):
        w = self.w
        w.background.run = lambda fn, done: done(fn())

        def groups():
            return {title: [rows.itemAt(i).widget() for i in range(rows.count())]
                    for title, (panel, rows) in w.runtime_groups.items() if not panel.isHidden()}

        with mock.patch.object(llamacpp, "executable", return_value="server"), \
                mock.patch.object(M.updates, "llama_build", return_value=123), \
                mock.patch.object(M.updates, "llama_release", return_value=(124, {124: {}}, {124: "Fix"})) as llama, \
                mock.patch.object(M.updates, "poly_version", return_value="v1"), \
                mock.patch.object(M.updates, "poly_status", return_value=("main · 1 new commit", "abcd", [("abcd", "Fix")])) as poly:
            w.check_poly()
            w.check_llama()
            self.assertEqual(groups(), {"Updates": [w.llama_row, w.poly_row], "More runtimes": [w.strata_row]})
            self.assertTrue(w.llama_row.divider.isHidden())
            self.assertFalse(w.poly_row.divider.isHidden())
            self.assertIn(w.choose_server, w.llama_row.menu.actions())
            self.assertIn(w.poly_folder, w.poly_row.menu.actions())
            self.assertTrue(w.llama_changes.isHidden())
            self.assertFalse(w.llama_row.path.isVisibleTo(w.llama_row))
            w.llama_row.menu.actions()[0].trigger()
            self.assertTrue(w.llama_row.path.isVisibleTo(w.llama_row))
            llama.return_value = (123, {}, {})
            w.check_llama()
            self.assertEqual(groups()["Installed"], [w.llama_row])
            self.assertTrue(w.poly_row.divider.isHidden())
            poly.return_value = ("main · Up to date", None, [])
            w.check_poly()
            self.assertEqual(groups(), {"Installed": [w.llama_row, w.poly_row], "More runtimes": [w.strata_row]})

    def test_runtime_checks_are_separate_from_studio_updates(self):
        w = self.w
        with mock.patch.object(w, "check_updates") as studio, mock.patch.object(w.background, "run") as worker:
            w.check_btn.click()
            studio.assert_not_called()
            worker.call_args.args[1]("v0.2.20")
            worker.call_args.args[1](("v0.2.20 → v0.2.21-poly.1", "v0.2.21-poly.1", [("abcd", "Fix prefill")]))
            self.assertTrue(w.poly_changes.isHidden())
            self.assertFalse(w.poly_changes.button.isHidden())
            w.poly_changes.button.click()
            self.assertFalse(w.poly_changes.isHidden())
            self.assertEqual(w.poly_changes.button.text(), "Hide changes")
            w.poly_changes.button.click()
            self.assertTrue(w.poly_changes.isHidden())
            self.assertIn("v0.2.21-poly.1", w.poly_row.versions.text())
            self.assertIn("v0.2.20 → v0.2.21-poly.1", w.poly_row.status.text())
            self.assertFalse(w.poly_update.isHidden())
        with mock.patch.object(w, "before_setup", return_value=False) as confirm:
            w.update_polystrata()
            self.assertIn("hasn’t been verified", confirm.call_args.args[0])
            with mock.patch.object(M.updates, "TESTED_POLY", w.poly_latest):
                w.update_polystrata()
                self.assertNotIn("hasn’t been verified", confirm.call_args.args[0])
        with mock.patch.object(w.background, "run") as worker:
            w.check_poly()
            worker.call_args.args[1]("v0.2.21-poly.1")
            worker.call_args.args[1](("Up to date", None, []))
            self.assertTrue(w.poly_changes.isHidden())
            self.assertTrue(w.poly_changes.button.isHidden())
            self.assertTrue(w.poly_update.isHidden())

    def test_failed_poly_setup_can_retry_even_after_git_updated(self):
        w = self.w
        with mock.patch.object(w, "run") as run, mock.patch.object(w.background, "run") as worker:
            w.update_polystrata()
            run.call_args.kwargs["then"](1)
            worker.call_args.args[1]("v0.2.21-poly.1")
            worker.call_args.args[1](("Up to date", None, []))
            self.assertIn("Update incomplete", w.poly_row.status.text())
            self.assertFalse(w.poly_update.isHidden())

    def test_bad_llama_download_is_discarded_before_extraction(self):
        asset = {"name": "llama-b124-bin-ubuntu-x64.tar.gz", "digest": "sha256:wrong", "size": 3}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(urllib.request, "urlopen", return_value=io.BytesIO(b"bad")):
            with self.assertRaisesRegex(ValueError, "checksum"):
                M.updates.install_llama(Path(folder), 124, asset, mock.Mock(), lambda: False)
            self.assertFalse(list(Path(folder).iterdir()))

    def test_runtime_checks_keep_installed_versions_on_failure(self):
        w = self.w
        with mock.patch.object(w.background, "run") as check, mock.patch.object(llamacpp, "executable", return_value="server"):
            w.check_llama()
            check.call_args.args[1](123)
            check.call_args.args[1](OSError())
            self.assertIn("b123", w.llama_row.status.text())
            self.assertTrue(w.llama_update.isHidden())
            self.assertFalse(w.llama_row.retry.isHidden())
            w.llama_row.retry.click()
            self.assertEqual(w.runtime_checks, {"llama"})
            check.call_args.args[1](123)
            check.call_args.args[1]((123, {}, {}))
            self.assertTrue(w.llama_row.retry.isHidden())
            w.check_poly()
            check.call_args.args[1]("v0.2.20")
            check.call_args.args[1](OSError())
            self.assertIn("v0.2.20", w.poly_row.status.text())
            self.assertNotIn("Up to date", w.poly_row.status.text())
            self.assertTrue(w.check_btn.isEnabled())
            self.assertFalse(w.poly_row.retry.isHidden())
            w.poly_row.retry.click()
            self.assertEqual(w.runtime_checks, {"poly"})
            self.assertTrue(w.poly_row.retry.isHidden())

    def test_llama_check_waits_for_github_reset(self):
        w = self.w
        error = urllib.error.HTTPError("", 403, "rate limit", {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "2000"}, None)
        self.addCleanup(error.close)
        with mock.patch.object(w.background, "run") as worker, mock.patch.object(llamacpp, "executable", return_value=""), \
                mock.patch.object(time, "time", return_value=1900) as now:
            w.check_llama()
            worker.call_args.args[1](error)
            self.assertIn("GitHub rate limit", w.llama_row.status.text())
            self.assertIn("Retry at", w.llama_row.retry.text())
            self.assertFalse(w.llama_row.retry.isEnabled())
            w.check_llama()
            self.assertEqual(worker.call_count, 1)
            self.assertTrue(w.check_btn.isEnabled())
            now.return_value = 2001
            w.update_buttons()
            w.llama_row.retry.click()
            self.assertEqual(worker.call_count, 2)
            self.assertTrue(w.llama_row.retry.isHidden())

    def test_runtime_note_names_the_blocking_download(self):
        w = self.w
        w.checked_server = ""
        for run, name in ((w.llama_run, "llama.cpp"), (w.strata_run, "Strata"), (w.studio_run, "PolyStudio")):
            run.fetching = True
            w.update_buttons()
            self.assertFalse(w.poly_update.isEnabled())
            self.assertFalse(w.runtime_note.isHidden())
            self.assertIn(name, w.runtime_note.text())
            run.fetching = False
            w.update_buttons()
            self.assertTrue(w.poly_update.isEnabled())
            self.assertTrue(w.runtime_note.isHidden())

    def test_update_all_confirms_once_and_images_can_start_during_all_three(self):
        w = self.w
        images = self.image_page()
        build = M.updates.TESTED_LLAMA + 1
        report = {"control": {"status": "available"}, "engine": {"status": "current"}, "hardware": {}}
        with mock.patch.object(llamacpp, "executable", return_value="server"), \
                mock.patch.object(M.strata, "executable", return_value="terminal"), \
                mock.patch.object(w.background, "run") as worker, mock.patch.object(M, "start_setup") as setup, \
                mock.patch.object(I, "start_group") as start, mock.patch.object(QMessageBox, "information") as info:
            w.check_llama()
            worker.call_args.args[1](build - 1)
            worker.call_args.args[1]((build, {build: {"CPU": {"size": 2000000}}}, {}))
            w.check_poly()
            worker.call_args.args[1]("v1")
            worker.call_args.args[1](("Update available", "v2", []))
            w.strata_checked("terminal", "v1", report)
            self.assertFalse(w.update_all_btn.isHidden())
            worker.reset_mock()
            QTimer.singleShot(0, lambda: app.activeModalWidget().reject())
            w.update_all_btn.click()
            self.assertFalse(w.busy())
            worker.assert_not_called()
            labels = []

            def accept():
                dialog = app.activeModalWidget()
                labels.append(dialog.labelText())
                dialog.accept()

            QTimer.singleShot(0, accept)
            w.update_all_btn.click()
            self.assertIn("hasn’t been tested", labels[0])
            self.assertIn("hasn’t been verified", labels[0])
            self.assertIn("Strata Terminal", labels[0])
            setup.assert_called_once_with(w.proc, M.ROOT, "--update")
            start.assert_called_once()
            worker.assert_called_once()
            self.assertTrue(w.proc and w.strata_run.running() and w.llama_run.running())
            self.assertTrue(w.update_all_btn.isHidden())
            for button in (w.llama_update, w.strata_update, w.poly_update, w.start_btn, w.update_btn):
                self.assertFalse(button.isEnabled())
            images.prompt.setPlainText("Sailboat")
            with mock.patch.object(images.background, "run") as render:
                images.go.click()
                render.assert_called_once()
                self.assertTrue(images.active)
            info.assert_not_called()
            w.llama_run.stop()
            worker.call_args.args[1](InterruptedError())
            self.assertTrue(images.active and w.proc and w.strata_run.running())
            self.assertTrue(w.llama_update.isEnabled())

    def test_update_during_image_generation_excludes_installs_and_failed_checks(self):
        w = self.w
        images = self.image_page()
        images.prompt.setPlainText("Sailboat")
        with mock.patch.object(images.background, "run"), mock.patch.object(w.background, "run") as worker, \
                mock.patch.object(M.strata, "executable", return_value="terminal"), \
                mock.patch.object(llamacpp, "executable", return_value=""), mock.patch.object(M, "start_setup"):
            images.go.click()
            self.assertTrue(images.active)
            self.assertTrue(w.check_btn.isEnabled())
            w.check_poly()
            worker.call_args.args[1]("v1")
            worker.call_args.args[1](("Update available", "v2", []))
            w.check_llama()
            worker.call_args.args[1]((123, {123: {"CPU": {"size": 200}}}, {}))
            w.strata_checked("terminal", "v1", OSError("offline"))
            self.assertEqual(w.pending_runtime_updates(), {"poly"})
            self.assertTrue(w.update_all_btn.isHidden())
            w.poly_update.click()
            self.assertTrue(w.proc and images.active)
            self.assertFalse(w.llama_update.isEnabled())
            self.assertFalse(w.strata_update.isEnabled())

    def test_individual_updates_leave_other_runtimes_usable(self):
        w = self.w
        report = {"control": {"status": "available"}, "engine": {"status": "current"}, "hardware": {}}
        with mock.patch.object(M.strata, "executable", return_value="terminal"), \
                mock.patch.object(I, "start_group"), mock.patch.object(M, "start_setup"), \
                mock.patch.object(w.background, "run") as worker:
            w.strata_checked("terminal", "v1", report)
            w.check_poly()
            worker.call_args.args[1]("v1")
            worker.call_args.args[1](("Update available", "v2", []))
            self.answers.append(No)
            w.update_all_btn.click()
            self.assertFalse(w.busy())
            w.strata_update.click()
            self.assertTrue(w.strata_run.running())
            self.assertFalse(w.strata_update.isEnabled())
            self.assertTrue(w.start_btn.isEnabled())
            self.row.set("2048")
            self.assertTrue(w.save_btn.isEnabled())
            w.poly_update.click()
            self.assertTrue(w.proc and w.strata_run.running())
            self.assertFalse(w.start_btn.isEnabled())
            self.assertFalse(w.save_btn.isEnabled())
            self.assertFalse(w.busy(llamacpp))
            self.assertIn("Updating Strata", w.setup_log.toPlainText())

    def test_updates_are_independent_and_polystrata_setup_leaves_llama_running(self):
        w = self.w
        self.running()
        w.srv["runtime"] = "llama.cpp"
        w.channel.setCurrentIndex(1)
        w.app_version = "v1.0.0"
        w.show_updates(("Update available", "One change"))
        with mock.patch.object(w.background, "run") as worker:
            w.check_poly()
            worker.call_args.args[1]("v0.2.20")
            worker.call_args.args[1](("Update available", "v0.2.21-poly.1", []))
        self.assertFalse(w.choose_server.isEnabled())
        self.assertFalse(w.poly_folder.isEnabled())
        with mock.patch.object(w, "run") as run, mock.patch.object(w, "stop_server") as stop:
            w.update_btn.click()
            self.assertEqual(run.call_args.args[:2], ("git", ["-C", str(M.STUDIO), "pull", "--ff-only"]))
            w.poly_update.click()
            self.assertEqual(run.call_args.args[:2], ("setup", ["--update"]))
            stop.assert_not_called()

    def test_shared_gguf_switches_settings_without_changing_polystrata(self):
        poly, c = self.w.selected()
        saved = poly.read_bytes()
        self.w.only_off_rec.setChecked(True)
        profile = llamacpp.register(M.model_path(c))
        self.addCleanup(profile.unlink, missing_ok=True)
        self.w.refresh_models()
        self.assertIs(self.w.cards[poly], self.w.cards[profile])
        self.assertTrue(self.w.add_runtime.isHidden())
        self.assertTrue(self.w.profile.isHidden())
        self.row.set("2048")
        self.answers[:] = [No, Yes]
        self.w.runtime_buttons["llama.cpp"].click()
        self.assertTrue(self.w.runtime_buttons["PolyStrata"].isChecked())
        self.assertFalse(self.w.runtime_buttons["llama.cpp"].isChecked())
        self.assertEqual(self.row.get(), "2048")
        self.w.runtime_buttons["llama.cpp"].click()
        self.assertEqual(self.w.cur, profile)
        self.assertTrue(self.w.only_off_rec.isHidden())
        self.assertTrue(self.w.advanced.isHidden())
        self.assertIn("llama.cpp", self.w.settings_title.text())
        self.assertIn("llama.cpp", self.w.benchmarks.model.currentText())
        self.assertFalse(any(row.is_changed() for row in self.w.rows.values()))
        self.assertNotEqual(self.w.preset_folder(), M.PRESETS)
        self.assertFalse(self.w.no_match.isVisibleTo(self.w.settings_w))
        self.running()
        self.w.srv["runtime"] = "llama.cpp"
        self.w.runtime_buttons["PolyStrata"].click()
        self.assertEqual(self.w.start_btn.text(), "Switch runtime")
        self.assertFalse(self.w.start_btn.isHidden())
        self.assertTrue(self.w.stop_btn.isHidden())
        self.w.nav[2].click()
        self.assertTrue(self.w.start_btn.isHidden())
        self.assertFalse(self.w.stop_btn.isHidden())
        self.w.nav[0].click()
        self.assertFalse(self.w.start_btn.isHidden())
        self.assertEqual(self.w.srv["loaded"], profile)
        self.assertTrue(self.w.only_off_rec.isChecked())
        self.assertEqual(poly.read_bytes(), saved)

    def test_first_start_without_any_runtime(self):
        with mock.patch.object(M, "ROOT", SANDBOX / "absent"), mock.patch.object(llamacpp, "executable", return_value=""), \
                mock.patch.object(M.Manager, "check_updates"):
            empty = M.Manager()
        self.addCleanup(empty.deleteLater)
        empty.timer.stop()
        empty.update_timer.stop()
        self.assertIn("Choose a runtime", empty.discover.prompt.text())
        self.assertEqual(empty.runtime_groups["More runtimes"][1].count(), 3)
        self.assertEqual(empty.poly_update.text(), "Install…")
        self.assertFalse(empty.poly_update.isHidden())

    def test_strata_runtime_setup_and_retry(self):
        w = self.w
        w.background.run = lambda fn, done: done(fn())
        with mock.patch.object(M, "graphics_cards", return_value=["RTX 4070"]), \
                mock.patch.object(M.updates, "strata_package", return_value={"size": 97000000}):
            w.refresh_strata()
        self.assertIn("RTX 4070", w.strata_row.versions.text())
        self.assertIn("97 MB", w.strata_row.status.text())
        with mock.patch.object(w, "install_strata") as install:
            w.strata_update.click()
            install.assert_called_once_with()
        w.strata_checked("", "", OSError("offline"))
        self.assertFalse(w.strata_row.retry.isHidden())
        self.assertTrue(w.strata_update.isHidden())
        with mock.patch.object(M.strata, "target", return_value=""):
            w.refresh_strata()
        self.assertTrue(w.strata_update.isHidden())
        self.assertFalse(w.choose_strata_action.isVisible())

    @mock.patch.object(M.strata, "executable", return_value=sys.executable)
    def test_strata_hardware_and_component_updates(self, _exe):
        w = self.w
        report = dict(control=dict(status="available", download_bytes=44000000),
                      engine=dict(status="install", download_bytes=800000000), hardware=dict(backend="metal"))
        w.strata_checked(sys.executable, "0.2.34", report)
        self.assertIn("44 MB", w.strata_row.status.text())
        self.assertIn("Metal", w.strata_row.versions.text())
        self.assertIn("--no-engine", M.strata.update_args(sys.executable, report))
        with mock.patch.object(w.strata_run, "update_strata") as update:
            w.strata_update.click()
            update.assert_called_once_with(sys.executable, report)
        report["control"]["status"] = "current"
        report["engine"] = dict(status="none-for-this-pc")
        w.strata_checked(sys.executable, "0.2.35", report)
        self.assertIn("No matching engine", w.strata_row.versions.text())
        self.assertNotIn("Strata", w.import_runtimes("qwen4exp"))
        self.assertTrue(w.strata_update.isHidden())
        report["engine"] = dict(status="current", installed=dict(version="1"))
        report["shape_engines"] = [dict(status="available", download_bytes=9000000)]
        w.strata_checked(sys.executable, "0.2.35", report)
        self.assertIn("9 MB", w.strata_row.status.text())
        self.assertNotIn("--no-engine", M.strata.update_args(sys.executable, report))
        self.assertIn("Strata", w.import_runtimes("qwen4exp"))

    def test_strata_install_preserves_selection_on_failure_and_cancel(self):
        w = self.w
        with mock.patch.object(w, "refresh_strata"), mock.patch.object(w, "fetch_release") as fetch, \
                mock.patch.object(M, "QSettings") as settings, mock.patch.object(w, "import_gguf") as resume:
            w.install_strata("model.strata")
            done = fetch.call_args.args[-1]
            done(ValueError("wrong checksum"))
            w.strata_run.stopping = True
            done(InterruptedError())
            settings.return_value.setValue.assert_not_called()
            resume.assert_not_called()
            w.strata_run.stopping = False
            with mock.patch.object(w, "strata_checked"), mock.patch.object(w, "refresh_models"):
                done((Path("new"), "1", dict(engine=dict(status="install"))))
            settings.return_value.setValue.assert_called_once_with(M.strata.SETTINGS_KEY, "new")
            resume.assert_called_once_with("model.strata", "Strata")

    @mock.patch.object(M.strata, "executable", return_value=sys.executable)
    @mock.patch.object(llamacpp, "executable", return_value=sys.executable)
    def test_add_runtime_waits_for_this_build_and_ignores_stale_results(self, _llama, _exe):
        w = self.w
        w.arch = "qwen4exp"
        with mock.patch.object(w.background, "run") as worker:
            w.show_profiles()
            check, done = worker.call_args.args
            self.assertTrue(w.add_runtime.isHidden())
            with mock.patch.object(llamacpp, "tokenizer", return_value=Path("llama-tokenize")), \
                    mock.patch.object(M.subprocess, "run"), mock.patch.object(M.strata, "run", side_effect=ValueError("Unknown variant")):
                done(check())
            self.assertEqual(w.other_runtimes, ["llama.cpp"])
            self.assertEqual(w.add_runtime.text(), "Add llama.cpp settings")
            w.show_profiles()
            worker.assert_called_once()
            w.refresh_models()
            done(["Strata"])
            self.assertTrue(w.add_runtime.isHidden())
            self.assertFalse(w.other_runtimes)

    def test_import_uses_file_checks_before_catalog_is_ready(self):
        w = self.w
        model = str(SANDBOX / "m.gguf")
        self.assertIsNone(w.discover.cat)
        with mock.patch.object(M.QFileDialog, "getOpenFileName", return_value=(model, "")), \
                mock.patch.object(M, "gguf_meta", return_value={"general.architecture": "muse-glimmer"}), \
                mock.patch.object(llamacpp, "executable", return_value=sys.executable), \
                mock.patch.object(llamacpp, "tokenizer", return_value=Path("llama-tokenize")), \
                mock.patch.object(w.background, "run", lambda fn, done: done(fn())), \
                mock.patch.object(M.subprocess, "run", side_effect=[None, subprocess.CalledProcessError(1, "setup")]), \
                mock.patch.object(w, "import_gguf") as add:
            w.add_model()
            add.assert_called_once_with(model, "llama.cpp")

    @mock.patch.object(M.strata, "executable", return_value=sys.executable)
    def test_strata_shared_weights_and_independent_profiles(self, _exe):
        w = self.w
        poly, c = w.selected()
        model = M.model_path(c)
        llama = llamacpp.register(model)
        self.addCleanup(llama.unlink, missing_ok=True)
        before = (poly.read_bytes(), llama.read_bytes())
        with mock.patch.object(w.background, "run", lambda fn, done: done(fn())), \
                mock.patch.object(M, "gguf_meta", return_value={"general.architecture": "qwen4exp"}), \
                mock.patch.object(M.strata, "run", return_value={"plan": {"candidate_selection": {"family": "qwen4"}}}):
            w.refresh_models()
        self.assertEqual(w.add_runtime.text(), "Add Strata settings")
        with mock.patch.object(w.background, "run", lambda fn, done: done(fn())), mock.patch.object(M.strata, "plan"):
            w.add_runtime.click()
        base, cfg = w.selected()
        self.addCleanup(base.unlink, missing_ok=True)
        self.assertEqual(cfg["runtime"], "Strata")
        self.assertEqual(len(w.cards[poly].runtimes), 3)
        self.assertTrue(w.add_runtime.isHidden())
        self.assertTrue(w.extra_flags.isHidden())
        self.assertTrue(w.draft_btn.isHidden())
        self.assertTrue(w.tune_btn.isHidden())
        self.assertFalse(w.rows["--context"].isHidden())
        self.assertIn("different runtime", self.load({"cfg:port": "9001"}))
        w.rows["--context"].set("16384")
        w.rows["--vision"].set("cpu")
        w.rows["cfg:port"].set("19082")
        self.assertTrue(w.save())
        self.assertEqual(M.strata.register(model), base)
        w.refresh_models()
        self.assertEqual(w.rows["--context"].get(), "16384")
        self.assertEqual(w.benchmark_details(base), (16384, ""))
        self.assertEqual(w.preset_folder(), base.parent / "presets")
        cmd = M.strata.command(w.selected()[1])
        self.assertEqual(cmd[cmd.index("--model-path") + 1], model)
        self.assertEqual(cmd[cmd.index("--vision") + 1], "cpu")
        self.assertEqual(cmd[cmd.index("--port") + 1], "19082")
        self.assertNotIn("--restart", cmd)
        self.running()
        w.srv["runtime"] = "Strata"
        w.runtime_buttons["PolyStrata"].click()
        self.assertEqual(w.start_btn.text(), "Switch runtime")
        self.assertIn("--prompt-batch", w.rows)
        with mock.patch.object(w, "stop_service") as stop:
            self.assertTrue(w.before_setup())
            stop.assert_not_called()
        w.runtime_buttons["llama.cpp"].click()
        self.assertIn("--gpu-layers", w.rows)
        self.assertEqual(before, (poly.read_bytes(), llama.read_bytes()))

    @mock.patch.object(M.strata, "executable", return_value=sys.executable)
    def test_strata_pack_and_plan_refusal_leave_current_server_running(self, _exe):
        w = self.w
        self.running()
        pack = SANDBOX / "Compact.strata"
        pack.touch()
        with mock.patch.object(w.background, "run", lambda fn, done: done(fn())), mock.patch.object(M.strata, "plan"):
            w.import_gguf(str(pack), "Strata")
        base, c = w.selected()
        self.addCleanup(base.unlink, missing_ok=True)
        self.assertTrue(w.add_runtime.isHidden())
        self.assertEqual(M.model_path(c), str(pack))
        self.assertTrue(w.runtime_buttons["llama.cpp"].isHidden())
        self.assertEqual(w.benchmark_details(base), (8192, ""))
        results = iter([ValueError("Unknown pack"), "Download engine?"])
        w.background.run = lambda fn, done: done(next(results))
        self.answers[:] = [No]
        with mock.patch.object(w, "stop_service") as stop, mock.patch.object(M.strata, "start") as launch:
            w.start()
            self.assertIn("Unknown pack", w.server_log.toPlainText())
            w.start()
            self.assertIsNone(w.launching)
            stop.assert_not_called()
            launch.assert_not_called()

    @mock.patch.object(M.strata, "executable", return_value=sys.executable)
    def test_strata_detached_launch_poll_benchmark_and_scoped_stop(self, _exe):
        w = self.w
        _, c = w.selected()
        with mock.patch.object(w.background, "run", lambda fn, done: done(fn())), mock.patch.object(M.strata, "plan"):
            w.import_gguf(M.model_path(c), "Strata")
        path, cfg = w.selected()
        self.addCleanup(path.unlink, missing_ok=True)
        self.addCleanup(M.remember, {})
        profile = "launch-" + cfg["preset"]
        plan = dict(settings=dict(model_path=M.model_path(c), access="local", port=8082),
                    profile=profile, download={}, warnings=[])
        status = dict(state="ready", api_url="http://127.0.0.1:8082", child_pid=os.getpid(), instance_id="owned")
        w.background.run = lambda fn, done: done(fn())
        health = {"model": c["model_name"], "loaded": True, "max_context": 8192, "service": "strata"}
        replies = [{"plan": plan}, {"profile": profile}, status, {}]
        with mock.patch.object(M.strata, "run", side_effect=replies) as run, \
                mock.patch.object(M, "port_in_use", return_value=False), \
                mock.patch.object(M, "get_json", side_effect=lambda port, route, key=None:
                                  {"/health": health, "/props": {"build_info": "Strata 0.1.84"}}.get(route, {})):
            w.start()
            self.assertEqual(w.srv["loaded"], path)
            self.assertEqual(w.srv["runtime"], "Strata")
            self.assertIn("--plan", run.call_args_list[0].args[0])
            self.assertNotIn("--plan", run.call_args_list[1].args[0])
            self.assertTrue(w.chat_btn.isEnabled())
            menus = []
            with mock.patch.object(QMenu, "exec", lambda menu, *a: menus.append(menu)), \
                    mock.patch.object(M.QDesktopServices, "openUrl") as opened:
                w.model_menu(w.cards[path], None)
                next(a for a in menus[0].actions() if a.text() == "Open Strata monitor").trigger()
                self.assertEqual(opened.call_args.args[0].toString(), "http://127.0.0.1:8082/#monitor")
            page = w.benchmarks
            page.post = mock.Mock()
            page.begin()
            self.assertEqual(page.meta["runtime"], "Strata")
            self.assertEqual(page.meta["version"], "0.1.84")
            page.cancel()
            w.stop()
            self.assertEqual(run.call_args.args[0][1:], ["runtime", "stop", "--profile", profile,
                                                         "--if-instance-id", "owned", "--json"])
            self.assertFalse(M.started())
        self.assertFalse(self.starts)

    def test_strata_names_only_native_nano_builds(self):
        c = dict(preset="polystudio-test", port=8082, exe="strata")
        for build in ("Compact", "Ultra"):
            path = f"/models/NemoChonk-Nano-95B-A7B-{build}.strata"
            cmd = M.strata.command(dict(c, args=["--model", path]))
            self.assertEqual(cmd[cmd.index("--model-path") + 1], path)
            self.assertEqual(cmd[cmd.index("--family") + 1], "nemochonk")
            self.assertEqual(cmd[cmd.index("--model") + 1], build)
            self.assertEqual(cmd[cmd.index("--custom-label") + 1], Path(path).stem)
        for suffix in ("Vision.strata", "DMTP5.strata", "Compact.gguf", "Preview-UD-IQ2_XXS.gguf"):
            cmd = M.strata.command(dict(c, args=["--model", "/models/NemoChonk-Nano-95B-A7B-" + suffix]))
            self.assertNotIn("--family", cmd)

    def test_strata_requires_matching_plan_and_refuses_reused_servers(self):
        c = dict(args=["--model", "/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"],
                 preset="polystudio-test", port=8082, exe="strata")
        cmd = M.strata.command(c)
        self.assertEqual(cmd[cmd.index("--family") + 1], "qwen4-35b-a3b")
        self.assertEqual(cmd[cmd.index("--model") + 1], "UD-IQ4_XS")
        plan = dict(settings=dict(model_path=M.model_path(c), access="local", port=8082), profile="launch-polystudio-test",
                    download=dict(engine_missing=True, text="Nothing to download"), model=dict(own_files=True))
        with mock.patch.object(M.strata, "run", return_value={"plan": plan}):
            warning = M.strata.plan(c)
            self.assertIn("download the engine", warning)
            self.assertIn("20 GiB", warning)
            self.assertNotIn("Nothing to download", warning)
        with mock.patch.object(M.strata, "run", return_value={"plan": {"settings": {"model_path": "other"}}}):
            with self.assertRaisesRegex(ValueError, "different model"):
                M.strata.plan(c)
        with mock.patch.object(M.strata, "run", return_value={"reused": True}):
            with self.assertRaisesRegex(ValueError, "outside Studio"):
                M.strata.start(c)

    @mock.patch.object(M.strata, "executable", return_value=sys.executable)
    @mock.patch.object(llamacpp, "executable", return_value="")
    def test_strata_filters_incompatible_downloads_and_checks_exact_files(self, _llama, _exe):
        w, d = self.w, self.w.discover
        self.assertNotIn("Strata", w.import_runtimes("muse-glimmer"))
        self.assertIn("Strata", w.import_runtimes("qwen4exp"))
        d.background.run = lambda fn, then: None
        d.ps_installed = False
        d.loaded({"cards": []}, True)
        d.chosen_runtime = "strata"
        d.families.setCurrentRow(1)
        d.show_variants(next(iter(I.FEATURED)), d.info, {"gguf": {"architecture": "muse-glimmer"},
                        "siblings": [{"rfilename": "Muse-Q4_K_M.gguf", "size": 1000}]})
        self.assertEqual(d.runtime.findData("strata"), -1)
        self.assertEqual(d.download.text(), "Set up llama.cpp")
        with mock.patch.object(w, "check_llama"), mock.patch.object(w, "check_poly"), mock.patch.object(w, "refresh_strata"):
            d.install()
            self.assertEqual(w.pages.currentIndex(), 3)
        model = SANDBOX / "unknown-build.gguf"
        model.touch()
        with mock.patch.object(M.strata, "plan", side_effect=ValueError("Unknown variant")):
            with self.assertRaisesRegex(ValueError, "Unknown variant"):
                M.strata.register(model)
        self.assertFalse(any(M.model_path(c) == str(model) for _, c in M.strata.configs()))

    def test_strata_validates_context_and_reports_terminal_errors(self):
        c = dict(args=["--model", "file.gguf"])
        with self.assertRaisesRegex(ValueError, "1,024"):
            M.strata.updated(c, {"--context": "1023"}, [])
        self.assertEqual(M.context_limit(M.strata.updated(c, {"--context": "1024"}, [])), 1024)
        with mock.patch.object(M.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 2, "", "usage: strata launch\nstrata launch: error: invalid context\n")):
            with self.assertRaisesRegex(ValueError, "invalid context"):
                M.strata.run(["strata"])
        error = json.dumps({"error": {"message": "this model type is not supported"}})
        with mock.patch.object(M.subprocess, "run", return_value=subprocess.CompletedProcess([], 5, error, "")):
            with self.assertRaisesRegex(ValueError, "could not identify this pack"):
                M.strata.run(["strata", "launch", "--model-path", "unknown.strata"])
            with self.assertRaisesRegex(ValueError, "llama.cpp"):
                M.strata.run(["strata", "launch", "--model-path", "unknown.gguf"])

    def test_occupied_port_keeps_running_model_and_saved_settings(self):
        self.running()
        w = self.w
        p, c = w.selected()
        before = p.read_bytes()
        w.srv["port"] = c["port"]
        with socket.socket() as sock, mock.patch.object(w, "stop_service") as stop:
            w.rows["cfg:port"].set("65536")
            w.restart()
            self.assertEqual(p.read_bytes(), before)
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            port = sock.getsockname()[1]
            w.rows["cfg:port"].set(str(port))
            w.restart()
            self.assertEqual(p.read_bytes(), before)
            self.assertFalse(w.prepare_start(p, dict(c, port=port)))
            stop.assert_not_called()
            w.srv["port"] = port
            stop.side_effect = sock.close
            self.assertTrue(w.prepare_start(p, dict(c, port=port)))
            stop.assert_called_once()

    def test_cancel_strata_while_checking_leaves_server_alone(self):
        w = self.w
        self.running()
        w.launching = M.strata.Launch()
        w.update_buttons()
        self.assertFalse(w.cancel_launch.isHidden())
        w.cancel_launch.click()
        with mock.patch.object(w, "stop_service") as stop:
            w.strata_plan(*w.selected(), "")
            stop.assert_not_called()
        self.assertIsNone(w.launching)

    def test_strata_cancel_after_engine_load_stops_only_the_new_instance(self):
        w = self.w
        w.launching = M.strata.Launch()
        w.cancel_strata()
        path, _ = w.selected()
        record = dict(instance="new", profile="launch-test", pid=os.getpid(), created=M.psutil.Process().create_time())
        w.background.run = lambda fn, done: done(fn())
        with mock.patch.object(M.strata, "stop") as stop:
            w.strata_done(path, record)
            stop.assert_called_once_with(dict(record, config=path.name))
        self.assertFalse(M.started())
        self.assertIsNone(w.launching)

    def test_downloaded_model_rejected_by_strata_keeps_files_and_shows_reason(self):
        run = I.SetupRun(self.w.setup_log)
        finished = []
        run.finished.connect(lambda code, config: finished.append((code, config)))
        file = SANDBOX / "downloaded.gguf"
        file.touch()
        with mock.patch.object(I, "download"), mock.patch.object(M.strata, "plan", side_effect=ValueError("Unknown build")):
            run.fetch("o/r", [], SANDBOX, ROOT, None, complete=lambda: M.strata.register(file))
            end = time.monotonic() + 5
            while not finished and time.monotonic() < end:
                app.processEvents()
        self.assertEqual(finished, [(1, None)])
        self.assertTrue(file.is_file())
        self.assertIn("Unknown build", run.detail.text())
        self.assertFalse(run.running())

    def test_chat_hides_image_action_for_text_only_servers(self):
        for enabled in (False, True):
            chat = M.Chat(dict(port=19999, health={"model": "active", "images": enabled}, runtime="Strata", label="test"))
            self.addCleanup(chat.close)
            self.assertEqual(b'id="attach" type="button" hidden' in chat.page, not enabled)

    def test_llamacpp_reports_loaded_context_only_for_the_selected_model(self):
        props = {"model_alias": "one", "default_generation_settings": {"n_ctx": 128}, "build_info": "b123",
                 "modalities": {"vision": False}}
        self.assertIsNone(llamacpp.health(props, {"model_name": "two"}))
        status = llamacpp.health(props, {"model_name": "one"})
        self.assertFalse(status["images"])
        self.assertEqual((status["max_context"], status["build_info"]), (128, "b123"))

    def test_downloads_run_side_by_side_and_the_rest_stays_usable(self):
        d = self.w.discover
        started = []
        d.start_run(("setup", "f", "A"), "Family · A", lambda run: (setattr(run, "fetching", True), started.append("A")))
        d.start_run(("variant", "o/r", "v"), "Repo · v", lambda run: (setattr(run, "fetching", True), started.append("v")))
        d.start_run(("setup", "f", "A"), "Family · A", lambda run: started.append("again"))   # already downloading
        self.assertEqual(started, ["A", "v"])
        self.assertEqual(len(d.runs), 2)
        self.assertTrue(d.running() and self.w.downloading())
        self.assertFalse(self.w.busy())
        self.assertFalse(d.downloads_box.isHidden())
        self.row.set("2048")                                # an edit can be saved meanwhile
        self.running()
        self.w.update_buttons()
        self.assertTrue(self.w.save_btn.isEnabled())
        self.assertTrue(self.w.start_btn.isEnabled())
        self.assertTrue(self.w.stop_btn.isEnabled())
        self.assertFalse(self.w.update_btn.isEnabled())     # updates and engine switches wait
        self.assertFalse(self.w.poly_update.isEnabled())
        self.assertFalse(self.w.choose_server.isEnabled())
        self.assertTrue(self.w.nav[3].isEnabled())
        self.assertFalse(self.w.runtime_note.isHidden())
        self.assertFalse(self.w.pictures.isEnabled())
        self.assertFalse(self.w.benchmarks.run.isEnabled())
        self.assertIn("downloads", self.w.benchmarks.status.text())

    def test_finished_and_stopped_downloads_leave_the_list_failed_ones_stay(self):
        d = self.w.discover
        added = []
        d.added.connect(added.append)
        for k in ("A", "B", "C"):
            d.start_run(("setup", "f", k), f"Family · {k}", lambda run: setattr(run, "fetching", True))
        a, b, c = (d.runs[("setup", "f", k)] for k in ("A", "B", "C"))
        a.fetching = False
        d.job_finished(a, 0, "cfg.json")
        self.assertEqual(added, ["cfg.json"])
        self.assertEqual(set(d.runs), {("setup", "f", "B"), ("setup", "f", "C")})
        c.fetching, c.stopping = False, True                # stopped by the user
        d.job_finished(c, 1, None)
        self.assertNotIn(("setup", "f", "C"), d.runs)
        b.fetching = False
        d.job_finished(b, 1, None)                          # failed: stays until dismissed
        self.assertIn(("setup", "f", "B"), d.runs)
        self.assertEqual(b.stop_btn.text(), "Dismiss")
        self.assertFalse(d.running())
        self.assertFalse(self.w.busy() or self.w.downloading())
        b.stop_btn.click()
        self.assertEqual(d.runs, {})
        self.assertTrue(d.downloads_box.isHidden())

    def test_download_button_follows_the_selected_size_not_the_whole_page(self):
        d = self.w.discover
        fam = {"family": "swift", "title": "Swift 1.5", "about": "Fast", "by": "ukisai", "experimental": False,
               "sizes": [], "images": False}
        d.cat, d.fams = {"recommendation": {}, "contexts": []}, {"swift": fam}
        d.background.run = lambda fn, then: None
        item = QListWidgetItem("Swift 1.5")
        item.setData(Qt.ItemDataRole.UserRole, ("family", fam))
        d.families.addItem(item)
        d.families.blockSignals(True)
        d.families.setCurrentItem(item)
        d.families.blockSignals(False)
        d.entry_changed(item)
        d.family, d.unsupported, d.info = fam, False, {}
        rows = [d.add_option({"family": "swift", "model": m, "download_gb": gb, "ram_needed_gb": 48,
                              "on_this_pc": "fits", "installed": False, "repo": "ukisai/Swift-1.5-GGUF"}, "")
                for m, gb in (("IQ2_XS", 68.0), ("Q4_K_M", 90.1))]
        d.sizes.setCurrentItem(rows[0])
        self.assertTrue(d.download.isEnabled() and d.download.text() == "Download with PolyStrata")
        d.start_run(d.key_of(d.selected()), "Swift 1.5 · IQ2_XS", lambda run: setattr(run, "fetching", True))
        self.assertFalse(d.download.isEnabled())
        self.assertEqual(d.download.text(), "Downloading…")
        d.sizes.setCurrentItem(rows[1])                     # another size starts alongside it
        self.assertTrue(d.download.isEnabled())
        self.assertEqual(d.download.text(), "Download with PolyStrata")
        d.sizes.setCurrentItem(rows[0])
        self.assertEqual(d.download.text(), "Downloading…")

    def test_wheel_over_the_size_table_or_readme_scrolls_the_page(self):
        d = self.w.discover
        d.detail_scroll.widget().setMinimumHeight(3000)
        self.w.show()
        self.w.pages.setCurrentIndex(1)
        d.detail_scroll.show()
        app.processEvents()
        bar = d.detail_scroll.verticalScrollBar()
        for area in (d.sizes, d.readme):
            bar.setValue(0)
            pos = QPointF(10, 10)
            app.sendEvent(area.viewport(), QWheelEvent(
                pos, area.viewport().mapToGlobal(pos), QPoint(0, 0), QPoint(0, -120), Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
            self.assertGreater(bar.value(), 0)
        self.w.hide()

    def test_closing_stops_every_running_download(self):
        d = self.w.discover
        for k in ("A", "B"):
            d.start_run(("setup", "f", k), f"Family · {k}", lambda run: setattr(run, "fetching", True))
        runs = list(d.runs.values())
        stopped = []
        for run in runs:
            run.stop = lambda wait=False, r=run: (stopped.append(r), setattr(r, "fetching", False))
        e = mock.Mock()
        self.answers[:] = [No]
        self.w.closeEvent(e)
        e.ignore.assert_called_once()
        self.assertEqual(stopped, [])
        e = mock.Mock()
        self.w.closeEvent(e)
        self.assertEqual(stopped, runs)
        e.accept.assert_called_once()

    def test_connect_uses_running_server_and_never_copies_its_key(self):
        self.running()
        self.w.srv.update(since=1, port=19876, health={"model": "actual"}, runtime="PolyStrata", key="runtime-secret")
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, XDG_CONFIG_HOME=folder, HERMES_HOME=folder), \
                mock.patch.object(self.w.background, "run"):
            dialog = C.Connections(self.w)
            dialog.show()
            self.addCleanup(dialog.close)
            dialog.inventory({"data": [{"id": "actual"}]})
            self.assertIn("discovery", dialog.entry)
            dialog.fixed.click()
            self.assertIn("actual", dialog.entry["models"])
            dialog.fixed.click()
            for index in range(4):
                dialog.tabs.setCurrentIndex(index)
                dialog.copy.click()
                snippet = app.clipboard().text()
                self.assertIn("127.0.0.1:19876/v1", snippet)
                self.assertNotIn("runtime-secret", snippet)
                if index < 2:
                    dialog.add.click()
                    self.assertNotIn("runtime-secret", dialog.path.read_text())
                    dialog.add.click()
                    self.assertFalse(dialog.path.exists())
                else:
                    self.assertIn("actual", snippet)

    def test_chat_browser_fallback_is_local_and_bound_to_the_running_model(self):
        self.running()
        self.w.srv.update(since=1, port=19999, health={"model": "active"}, runtime="PolyStrata",
                          label="A <test>", key="test-runtime-key")
        self.w.update_buttons()
        self.addCleanup(self.w.close_chat)
        with mock.patch.dict(sys.modules, {"PyQt6.QtWebEngineWidgets": None}), \
                mock.patch.object(M.QDesktopServices, "openUrl", return_value=True) as opened:
            self.w.chat_btn.click()
        chat = self.w.chat
        self.assertEqual(opened.call_args.args[0].toString(), chat.url)
        self.assertEqual(chat.server_address[0], "127.0.0.1")
        self.assertEqual(chat.model, "active")
        with urllib.request.urlopen(chat.url, timeout=2) as page:
            body = page.read().decode()
            self.assertIn("A &lt;test&gt;", body)
            self.assertNotIn(self.w.srv["key"], body)
        self.assertTrue(chat.matches(dict(self.w.srv, health=None)))
        self.assertFalse(chat.matches(dict(self.w.srv, since=2)))
        self.assertFalse(chat.matches(dict(self.w.srv, health={"model": "other"})))
        self.w.close_chat()
        self.assertEqual(chat.socket.fileno(), -1)

    def test_chat_rejects_other_origins_and_remote_images(self):
        chat = M.Chat(dict(port=19999, health={"model": "active"}, runtime="llama.cpp", label="test"))
        self.addCleanup(chat.close)
        for origin, image, status in [("https://example.org", None, 403),
                                      ("http://" + chat.host, "https://example.org/image.png", 400)]:
            req = urllib.request.Request(chat.url, json.dumps([{"text": "test", "image": image}]).encode(),
                                         {"Origin": origin, "Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(req, timeout=2)
            self.assertEqual(error.exception.code, status)
            error.exception.close()

    def test_right_click_on_a_model_opens_its_actions(self):
        self.w.show()
        item = self.w.cards[self.w.cur]
        rect = self.w.models.visualItemRect(item)
        seen = []
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, rect.center(),
                                  self.w.models.viewport().mapToGlobal(rect.center()))
        with mock.patch.object(QMenu, "exec", lambda menu, *a: seen.append(menu)):
            app.sendEvent(self.w.models.viewport(), event)
        actions = {a.text(): a for a in seen[0].actions()}
        self.assertTrue({"Start", "Stop", "Open chat", "Chat in browser", "Show in folder", "Copy model path",
                         "Copy settings path", "Remove from list…"} <= actions.keys())
        actions["Copy model path"].trigger()
        self.assertEqual(app.clipboard().text(), M.model_path(self.w.selected()[1]))
        self.w.hide()

    def test_family_hover_and_click(self):
        models = M.InstalledModels()
        models.setStyleSheet(M.style())
        models.grouped = True
        item = QListWidgetItem("a")
        models.add_family("TestFam", [item, QListWidgetItem("b")])
        models.show()
        models.setFocus()
        app.processEvents()
        button = models.itemWidget(models.item(0))
        view = models.viewport()
        family, model = button.geometry().center(), models.visualItemRect(item).center()

        def hover(pos):
            QTest.mouseMove(models.windowHandle(), view.mapTo(models, pos))
            image = view.grab().toImage()
            return tuple(image.pixelColor(p * image.devicePixelRatio()).name() for p in (family, model))

        plain, lit = hover(model)
        self.assertNotEqual(plain, lit)
        self.assertEqual(hover(family), (lit, plain))
        self.assertEqual(hover(model), (plain, lit))
        for click in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            hover(family)
            QTest.mouseClick(models.windowHandle(), click, pos=view.mapTo(models, family))
            self.assertEqual(hover(model), (plain, lit))
            self.assertFalse(button.hasFocus())
            self.assertTrue(button.isChecked())
        QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=button.rect().center())
        self.assertFalse(button.hasFocus())
        self.assertFalse(button.isChecked())          # the click still collapses the family
        QTest.keyClick(models, Qt.Key.Key_Tab)
        self.assertTrue(button.hasFocus())
        self.assertEqual(hover(model)[0], plain)
        QTest.keyClick(button, Qt.Key.Key_Space)
        self.assertTrue(button.isChecked())
        models.hide()


class DownloadTest(unittest.TestCase):
    def test_strata_platform_packages(self):
        for system, machine, target in [("win32", "AMD64", "windows-x86_64"), ("darwin", "arm64", "macos-arm64"),
                                        ("linux", "x86_64", "linux-x86_64"), ("darwin", "x86_64", "")]:
            with self.subTest(system=system, machine=machine), mock.patch.object(sys, "platform", system), \
                    mock.patch.object(M.strata.platform, "machine", return_value=machine):
                self.assertEqual(M.strata.target(), target)
                if target:
                    suffix = "zip" if system == "win32" else "tar.gz"
                    line = f"{target} 1.2.3 strata-control-1.2.3-{target}.{suffix} {'a'*64} 42"
                    with mock.patch.object(urllib.request, "urlopen", return_value=io.BytesIO(line.encode())):
                        self.assertEqual(M.updates.strata_package(target)["size"], 42)

    def test_strata_rejects_bad_download_before_running_it(self):
        folder = Path(tempfile.mkdtemp(dir=SANDBOX))
        asset = dict(name="package", size=3, digest="sha256:" + "a"*64)
        with mock.patch.object(urllib.request, "urlopen", return_value=io.BytesIO(b"bad")), \
                mock.patch.object(M.strata, "version") as launch, self.assertRaisesRegex(ValueError, "checksum"):
            M.updates.install_strata(folder, mock.Mock(), lambda: False, asset=asset)
        launch.assert_not_called()
        self.assertFalse(list(folder.iterdir()))

    def test_only_complete_models_are_listed(self):
        names = ["q-00002-of-00002.gguf", "q-00001-of-00002.gguf", "mmproj.gguf", "model-imatrix.gguf",
                 "bad-00001-of-00003.gguf", "mtp-Q8_0.gguf", "alt/other.gguf"]
        info = {"siblings": [{"rfilename": n, "size": 20, "lfs": {"sha256": "abc"}} for n in names]}
        variants = dict(I.repo_variants(info))
        self.assertEqual(set(variants), {"q", "alt/other"})
        self.assertEqual([f[0] for f in variants["q"]], [names[1], names[0], names[5]])
        self.assertEqual(variants["alt/other"][0], ("alt/other.gguf", 20, "abc"))

    def test_complete_part_file_is_checked_not_fetched_again(self):
        import hashlib
        folder = Path(tempfile.mkdtemp(dir=SANDBOX))
        data = b"x" * 1000
        (folder / "a.gguf.part").write_bytes(data)
        with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("fetched again")):
            I.download("o/r", [("a.gguf", len(data), hashlib.sha256(data).hexdigest())], folder, lambda e: None,
                       lambda: False)
        self.assertEqual((folder / "a.gguf").read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
