import inspect

import torch

from .utils import get_vae_downscale_factor, tensor_to_pil_rgba

try:
    import comfy.sample
    import comfy.samplers
    import comfy.utils
except Exception:
    comfy = None

try:
    import latent_preview
except Exception:
    latent_preview = None


def _prepare_preview_callback(work_model, steps: int, preview_mode: str = "auto"):
    mode = str(preview_mode or "auto").lower().strip()
    if mode == "off" or latent_preview is None:
        return None
    if not hasattr(latent_preview, "prepare_callback"):
        return None
    try:
        if mode == "latent_rgb" and hasattr(latent_preview, "LatentPreviewMethod"):
            l2rgb = getattr(latent_preview.LatentPreviewMethod, "Latent2RGB", None)
            if l2rgb is not None:
                orig = getattr(latent_preview, "preview_method", None)
                try:
                    latent_preview.preview_method = l2rgb
                    return latent_preview.prepare_callback(work_model, steps)
                finally:
                    try:
                        latent_preview.preview_method = orig
                    except Exception:
                        pass
        return latent_preview.prepare_callback(work_model, steps)
    except Exception:
        return None


def _run_sample(
    work_model,
    noise: torch.Tensor,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    positive,
    negative,
    latent_image: torch.Tensor,
    denoise: float,
    start_step=None,
    last_step=None,
    force_full_denoise: bool = True,
    noise_mask=None,
    callback=None,
    seed: int = 0,
):
    if comfy is None or not hasattr(comfy, "sample"):
        raise RuntimeError("ComfyUI 'comfy.sample' module is unavailable.")

    fn = comfy.sample.sample
    kwargs = {
        "denoise": float(denoise),
        "disable_noise": False,
        "start_step": start_step,
        "last_step": last_step,
        "force_full_denoise": bool(force_full_denoise),
        "noise_mask": noise_mask,
        "callback": callback,
        "disable_pbar": False,
        "seed": int(seed),
    }
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not has_var_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    except Exception:
        pass

    return fn(
        work_model,
        noise,
        int(steps),
        float(cfg),
        str(sampler_name),
        str(scheduler),
        positive,
        negative,
        latent_image,
        **kwargs,
    )


def sample_and_decode_latent(
    work_model,
    vae,
    positive,
    negative,
    latent: dict,
    target_w: int,
    target_h: int,
    enc_resolution: int,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    denoise: float,
    force_zero_latent: bool = False,
    stage_schedule=None,
    preview_mode: str = "auto",
    preserve_latent_shape: bool = False,
    sigmas=None,
):
    """Run ComfyUI sampling with live preview callback and decode via VAE.
    Returns (decoded_tensor [1, H, W, 3], pil_rgb, out_w, out_h)."""
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError("Expected latent dict with 'samples' tensor.")

    lat_samples = latent["samples"]
    if comfy is not None and hasattr(comfy, "sample") and hasattr(comfy.sample, "fix_empty_latent_channels"):
        try:
            lat_samples = comfy.sample.fix_empty_latent_channels(work_model, lat_samples)
        except Exception:
            pass

    if not preserve_latent_shape and lat_samples.ndim == 4:
        ds = get_vae_downscale_factor(vae, enc_resolution=enc_resolution)
        want_h = max(4, int(round(float(target_h) / float(ds))))
        want_w = max(4, int(round(float(target_w) / float(ds))))
        if lat_samples.shape[-2] != want_h or lat_samples.shape[-1] != want_w:
            if force_zero_latent:
                lat_samples = torch.zeros(
                    [lat_samples.shape[0], lat_samples.shape[1], want_h, want_w],
                    dtype=lat_samples.dtype,
                    device=lat_samples.device,
                )
            elif comfy is not None and hasattr(comfy, "utils"):
                lat_samples = comfy.utils.common_upscale(lat_samples, want_w, want_h, "bilinear", "disabled")
            else:
                lat_samples = torch.nn.functional.interpolate(
                    lat_samples, size=(want_h, want_w), mode="bilinear", align_corners=False
                )

    if force_zero_latent:
        lat_samples = torch.zeros_like(lat_samples)

    noise_mask = latent.get("noise_mask", None)
    batch_inds = latent.get("batch_index", None)
    noise = comfy.sample.prepare_noise(lat_samples, int(seed), batch_inds)
    cb = _prepare_preview_callback(work_model, int(steps), preview_mode=preview_mode)

    if stage_schedule and isinstance(stage_schedule, (list, tuple)) and len(stage_schedule) > 0:
        cur_lat = lat_samples
        for st_idx, (st_model, st_pos, st_neg, st_start, st_end) in enumerate(stage_schedule):
            is_last = (st_idx == len(stage_schedule) - 1)
            st_noise = noise if st_idx == 0 else torch.zeros_like(cur_lat)
            cur_lat = _run_sample(
                work_model=st_model,
                noise=st_noise,
                steps=int(steps),
                cfg=float(cfg),
                sampler_name=sampler_name,
                scheduler=scheduler,
                positive=st_pos,
                negative=st_neg,
                latent_image=cur_lat,
                denoise=float(denoise),
                start_step=int(st_start),
                last_step=int(st_end),
                force_full_denoise=is_last,
                noise_mask=noise_mask,
                callback=cb,
                seed=int(seed),
            )
        sampled = cur_lat
    elif sigmas is not None and comfy is not None and hasattr(comfy, "sample") and hasattr(comfy.sample, "sample_custom"):
        sampler_obj = comfy.samplers.sampler_object(str(sampler_name))
        sampled = comfy.sample.sample_custom(
            work_model,
            noise,
            float(cfg),
            sampler_obj,
            sigmas,
            positive,
            negative,
            lat_samples,
            noise_mask=noise_mask,
            callback=cb,
            disable_pbar=False,
            seed=int(seed),
        )
    else:
        sampled = _run_sample(
            work_model=work_model,
            noise=noise,
            steps=int(steps),
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            positive=positive,
            negative=negative,
            latent_image=lat_samples,
            denoise=float(denoise),
            start_step=None,
            last_step=None,
            force_full_denoise=True,
            noise_mask=noise_mask,
            callback=cb,
            seed=int(seed),
        )

    decoded = vae.decode(sampled)
    if isinstance(decoded, (tuple, list)):
        decoded = decoded[0]
    decoded = decoded.detach().cpu().float()
    if decoded.ndim == 5:
        decoded = decoded[:, 0]
    if decoded.ndim == 3:
        decoded = decoded.unsqueeze(0)
    decoded = decoded[:1, :, :, :3].clamp(0.0, 1.0).contiguous()

    pil_rgb = tensor_to_pil_rgba(decoded).convert("RGB")
    out_w, out_h = pil_rgb.size
    return decoded, pil_rgb, int(out_w), int(out_h)
