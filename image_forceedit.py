"""Private ComfyUI nodes for FLUX.3 Klein and Fibo Edit Turbo.

Adapted from ming053l/ForceEdit (1550ff24, Apache-2.0, see ForceEdit-LICENSE).
PABConfig.fast, pixel passing. Uses ComfyUI's BCHW latents and Euler predictions.
"""
import logging
import math
import re
from itertools import pairwise
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


def blur(x, side):
    kernel = x.new_tensor([side, 1., side])
    kernel = kernel / kernel.sum()
    x = F.conv2d(F.pad(x, (1, 1, 0, 0), mode="replicate"), kernel.view(1, 1, 1, 3))
    return F.conv2d(F.pad(x, (0, 0, 1, 1), mode="replicate"), kernel.view(1, 1, 3, 1))


def edit_mask(previous, anchor, current):
    """ForceEdit's dual-reference latent detector, including global reset."""
    diff = current - previous
    median = diff.flatten(2).median(2).values[:, :, None, None]
    reset = ((diff.square().mean(1) > .60**2).float().mean() > .55) | (median.square().mean() > .38**2)

    def score(x):
        sobel = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
        kernels = torch.stack((sobel, sobel.T))[:, None]
        edges = F.conv2d(F.pad(x.transpose(0, 1), (1, 1, 1, 1), mode="replicate"), kernels)
        energy = edges.square().sum(1).mean(0)
        return (x.square().mean(1, keepdim=True) + .65**2 * energy + 1e-12).sqrt()

    other = current - anchor
    change = torch.minimum(score(diff - median), score(other - other.flatten(2).median(2).values[:, :, None, None]))
    raw = (blur(change, math.exp(-.5 / .7**2)) > .45).float()
    clean = raw * (F.conv2d(raw, raw.new_ones(1, 1, 3, 3), padding=1) >= 1.5)
    cross = raw.new_tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]])[None, None]
    mask = blur((F.conv2d(clean, cross, padding=1) > .5).float(), .5)
    return torch.where(reset, 1., mask)


def sample(model, noise, sigmas, *, previous, anchor, extra_args, callback, disable):
    previous, anchor = previous.to(noise.device), anchor.to(noise.device)
    x = noise
    mask = None
    for i, (sigma, following) in enumerate(pairwise(sigmas)):
        clean = model(x, sigma.expand(x.shape[0]), **extra_args).float()
        if callback:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": clean})
        if i == len(sigmas) - 2:
            # At sigma_next=0 and beta_flow=1, velocity blending lands here.
            return torch.lerp(anchor, clean, mask) if mask is not None else clean
        x = x + (x - clean) / sigma * (following - sigma)
        if i == len(sigmas) - 3:
            mask = edit_mask(previous, anchor, clean)
            x = torch.lerp(torch.lerp(anchor, noise, following), x, mask)


def state_path(token):
    import folder_paths

    if not re.fullmatch("[0-9a-f]{32}", token):
        raise ValueError("Invalid ForceEdit state.")
    return Path(folder_paths.base_path) / f"{token}.safetensors"


class Prepare:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
                             "source": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "SAMPLER", "STUDIO_ANCHOR")
    FUNCTION = "prepare"

    def prepare(self, positive, negative, source):
        import comfy.samplers
        import node_helpers

        previous = positive[0][1]["reference_latents"][0].float()
        # ComfyUI caches this node after Studio deletes the temporary input.
        anchor = load_file(state_path(source))["anchor"].to(previous.device, copy=True) if source else previous
        if anchor.shape != previous.shape or anchor.dtype != previous.dtype or not torch.isfinite(anchor).all():
            raise ValueError("Invalid ForceEdit reference. Add the PNG again to start a new sequence.")
        values = {"reference_latents": [torch.lerp(previous, anchor, .90)]}
        sampler = comfy.samplers.KSAMPLER(sample, {"previous": previous, "anchor": anchor})
        return (node_helpers.conditioning_set_values(positive, values),
                node_helpers.conditioning_set_values(negative, values), sampler, (previous, anchor))


class Commit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "vae": ("VAE",), "state": ("STUDIO_ANCHOR",),
                             "target": ("STRING",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "commit"

    def commit(self, image, vae, state, target):
        previous, anchor = state
        image = (image.clamp(0, 1) * 255).round() / 255
        current = vae.encode(image).float().to(anchor.device)
        mask = edit_mask(previous, anchor, current)
        logging.getLogger(__name__).info("ForceEdit: updated %.1f%% of the reference", 100 * mask.mean().item())
        updated = torch.lerp(anchor, current, mask)
        save_file({"anchor": updated.contiguous()}, state_path(target))
        return (image,)


NODE_CLASS_MAPPINGS = {"StudioForceEdit": Prepare, "StudioForceEditCommit": Commit}
