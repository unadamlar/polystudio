"""Local image recipes and a private, on-demand ComfyUI process."""
import http.client
import json
import os
import socket
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Model:
    name: str
    weights: str
    kind: str
    steps: int
    cfg: int = 1
    encoder: str = "qwen3vl_4b_int8_convrot"
    decoder: str = "flux2-vae"

    def files(self):
        return (f"diffusion_models/{self.weights}.safetensors", f"text_encoders/{self.encoder}.safetensors",
                f"vae/{self.decoder}.safetensors")


QWEN = dict(encoder="qwen3vl_8b_int8_convrot", decoder="qwen_image_2.1_vae_bf16")
MODELS = {
    "flux": Model("FLUX.3 Klein", "flux3-image-klein-int8-convrot", "flux3", 16),
    "fibo": Model("Fibo 2.0 Dev", "fibo2_dev_int8_convrot", "fibo2", 20, 5),
    "edit": Model("Fibo 2.0 Edit Turbo", "fibo2_edit_turbo_int8_convrot", "fibo2", 4),
    "ming": Model("Ming 0.2 Design", "ming_image_0.2_design_int8_convrot", "qwen_image", 12,
                  encoder="ming_image_0.2_ling_mini_2.0_w4a8", decoder="ming_image_vae_bf16"),
    "turbo": Model("Qwen Image 2.1 Turbo", "qwen_image_2.1_turbo_int8_convrot", "qwen_image", 8, **QWEN),
    "qwen": Model("Qwen Image 2.1", "qwen_image_2.1_int8_convrot", "qwen_image", 20, **QWEN),
    "minimax": Model("MiniMax H3 Image", "minimax_h3_image_pruned_w4a8", "minimax", 6,
                     encoder="qwen3vl_32b_minimax_h3_nvfp4_awq", decoder="minimax_h3_image_vae_fp16"),
}


def workflow(key, prompt, width, height, seed, reference=None):
    model = MODELS[key]
    if key == "edit" and not reference:
        raise ValueError("Add an image for Fibo Edit Turbo.")
    graph = {}

    def node(name, kind, **inputs):
        graph[name] = {"class_type": kind, "inputs": inputs}
        return [name, 0]

    net = node("model", "UNETLoader", unet_name=model.weights + ".safetensors", weight_dtype="default")
    clip = node("clip", "CLIPLoader", clip_name=model.encoder + ".safetensors", type=model.kind)
    vae = node("vae", "VAELoader", vae_name=model.decoder + ".safetensors")
    dims = dict(width=width, height=height)
    ref = node("source", "LoadImage", image=reference) if reference else None
    inputs = dict(clip=clip, prompt=prompt, vae=vae)
    if ref:
        inputs["images.image_1"] = ref
    if model.kind == "fibo2":
        pos = node("text", "TextEncodeFibo2", **inputs, negative_prompt="", batch_size=1, **dims)
        neg, latent = ["text", 1], ["text", 2]
    elif key in ("qwen", "turbo"):
        pos = node("text", "TextEncodeQwenImage21", **inputs, negative_prompt="", resolution=0)
        neg = ["text", 1]
        latent = ["text", 2] if ref else node("latent", "EmptyLatentImage", **dims, batch_size=1)
    else:
        neg = node("negative", "CLIPTextEncode", clip=clip, text="")
        if key == "minimax":
            # MiniMax numbers its picture inputs from zero.
            if ref:
                inputs["images.image_0"] = inputs.pop("images.image_1")
            pos = node("text", "MiniMaxH3ImageConditioning", **inputs, **dims)
            latent = ["text", 1]
        elif key == "ming":
            pos = node("text", "TextEncodeMingImageEdit", **inputs)
            latent = node("latent", "EmptySD3LatentImage", **dims, batch_size=1)
        else:
            pos = node("text", "CLIPTextEncode", clip=clip, text=prompt)
            if ref:
                pos = node("condition", "ReferenceMultiLatent", positive=pos, negative=neg, vae=vae,
                           resolution="keep resolution", **{"images.image0": ref})
                neg = ["condition", 1]
            latent = node("latent", "EmptyFlux2LatentImage", **dims, batch_size=1)
    sample = dict(model=net, positive=pos, negative=neg, latent_image=latent, cfg=model.cfg)
    if key == "turbo":
        sigmas = node("schedule", "ManualSigmas",
                      sigmas="1, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0")
        method = node("method", "KSamplerSelect", sampler_name="euler")
        result = node("sample", "SamplerCustom", **sample, add_noise=True, noise_seed=seed, sampler=method, sigmas=sigmas)
    else:
        result = node("sample", "KSampler", **sample, steps=model.steps, seed=seed, sampler_name="euler",
                      scheduler="simple", denoise=1.)
    image = node("decode", "VAEDecode", samples=result, vae=vae)
    node("save", "SaveImage", images=image, filename_prefix=key)
    return graph


@dataclass(frozen=True)
class Installation:
    comfy: Path
    python: Path
    models: Path

    def problem(self):
        if not (self.comfy / "main.py").is_file():
            return "Choose the ComfyUI folder containing main.py."
        if not self.python.is_file():
            return "Choose the Python executable from ComfyUI’s environment."
        if not (self.models / "diffusion_models").is_dir():
            return "Choose the folder containing diffusion_models, text_encoders and vae."
        return ""

    def missing(self, key):
        return [name for name in MODELS[key].files() if not (self.models / name).is_file()]


class Engine:
    """Only Studio submits to this process. Closing it releases the model cache."""
    process = None
    temp = None

    def stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            self.process = None
        if self.temp:
            self.temp.cleanup()
            self.temp = None

    def request(self, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST" if body else "GET", path, json.dumps(body).encode() if body else None,
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = json.load(response)
            if response.status != 200:
                raise RuntimeError(f"ComfyUI rejected this request: {str(data.get('node_errors') or data)[:450]}")
            return data
        finally:
            conn.close()

    def check(self):
        if self.process.poll() is not None:
            log = (self.root / "engine.log").read_text(errors="replace").strip().splitlines()
            raise RuntimeError("ComfyUI stopped. " + (log[-1][:400] if log else "Check the Python environment."))

    def start(self, install, cancelled):
        if self.process and self.process.poll() is None:
            return
        self.stop()
        self.temp = tempfile.TemporaryDirectory(prefix="polystudio-images-")
        self.root = Path(self.temp.name)
        (self.root / "input").mkdir()
        paths = self.root / "paths.yaml"
        paths.write_text(json.dumps({"studio": dict(base_path=str(install.models), is_default=True,
                                                   diffusion_models="diffusion_models", text_encoders="text_encoders",
                                                   vae="vae")}))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        with (self.root / "engine.log").open("wb") as log:
            self.process = subprocess.Popen(
                [install.python, install.comfy / "main.py", "--listen", "127.0.0.1", "--port", str(self.port),
                 "--offline", "--disable-all-custom-nodes", "--disable-auto-launch", "--disable-metadata",
                 "--base-directory", self.root, "--extra-model-paths-config", paths, "--reserve-vram", "1.0"],
                cwd=install.comfy, env={**os.environ, "HF_HUB_OFFLINE": "1"}, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        while not cancelled.wait(.25):
            self.check()
            try:
                self.request("/system_stats")
                return
            except ConnectionRefusedError:
                continue
        raise InterruptedError

    def render(self, key, prompt, width, height, seed, source, cancelled):
        self.check()
        reference = None
        if source:
            reference = uuid.uuid4().hex + ".png"
            (self.root / "input" / reference).write_bytes(source.read_bytes())
        graph = workflow(key, prompt, width, height, seed, reference)
        start = time.monotonic()
        job = self.request("/prompt", {"prompt": graph})["prompt_id"]
        while not cancelled.wait(.4):
            self.check()
            record = self.request("/history/" + job).get(job)
            if not record:
                continue
            if "save" not in record["outputs"]:
                for event, details in record["status"]["messages"]:
                    if event == "execution_error":
                        raise RuntimeError(details.get("exception_message", "Image generation failed.")[:450])
                raise RuntimeError("ComfyUI stopped before saving the image.")
            image = record["outputs"]["save"]["images"][0]
            path = self.root / "output" / Path(image["filename"]).name
            return path, time.monotonic() - start
        raise InterruptedError
