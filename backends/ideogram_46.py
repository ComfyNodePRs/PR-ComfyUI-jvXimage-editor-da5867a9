import random

import torch

from ..core.sampler import sample_and_decode_latent
from ..core.utils import (
    MAGIC_PROMPT_LORA_AUTO_CHOICE,
    get_vae_downscale_factor,
    get_vae_latent_channels,
    has_comfy_node,
    invoke_comfy_node,
    resolve_magic_prompt_lora_clip,
    tensor_to_pil_rgba,
    zero_out_conditioning,
)
from .base import BackendCapabilities, ImageEditorBackend


class Ideogram46Backend(ImageEditorBackend):
    """Backend adapter for Ideogram 4.6 dev (ComfyUI v0.48.0+ native support).
    - 9.3B Lumina2/NextDiT single-stream DiT with Qwen3-VL-8B (`type: ideogram4`) + FLUX.2 VAE.
    - CFG-free 12-step flow matching using Ideogram4Scheduler (mu=1.25, std=2.25, alpha=0.25).
    - Follows official ComfyUI workflow (`image_ideogram_4_6_image_edit.json`):
      * `Ideogram46MagicPrompt` on a CLIP-only LoRA clone (`images.image1..`, `width`, `height`,
        `max_length=8192`, `temperature=0.7`, `top_k=20`, `top_p=0.8`), encoded verbatim with clean CLIP.
      * 32px-grid snapping for every reference image (`image 1 .. image 5`), encoded via
        `ReferenceMultiLatent` (with `ReferenceLatent` + `EmptyFlux2LatentImage` fallback).
      * Optional `Ideogram46Snapback` (auto-bypassed during 3D Camera Angle viewpoint changes)."""

    def __init__(
        self,
        model,
        clip,
        vae,
        mu: float = 1.25,
        std: float = 2.25,
        alpha: float = 0.25,
        magic_prompt_lora: str = MAGIC_PROMPT_LORA_AUTO_CHOICE,
        magic_prompt_strength: float = 1.0,
        use_snapback: bool = False,
    ):
        super().__init__(
            model=model,
            clip=clip,
            vae=vae,
            capabilities=BackendCapabilities(
                backend_id="ideogram_46",
                display_name="Ideogram 4.6 dev",
                default_steps=12,
                default_draft_steps=4,
                default_draft_scale=0.25,
                default_cfg=1.0,
                default_sampler="euler",
                default_scheduler="simple",
                default_multiple=32,
                default_guide_mode="coords",
                supports_negative=False,
                supports_regional_cond=False,
                supports_image_tags=False,
                max_ref_images=5,
                min_crop_long=1024,
                min_long_edge=0,
                min_draft_side=256,
                force_cfg=1.0,
                preserve_latent_shape=False,
                use_crop_edit_for_bboxes=True,
                use_json_bbox_prompt=False,
            ),
        )
        self.mu = float(mu if mu is not None else 1.25)
        self.std = float(std if std is not None else 2.25)
        self.alpha = float(alpha if alpha is not None else 0.25)
        self.magic_prompt_lora = str(magic_prompt_lora or MAGIC_PROMPT_LORA_AUTO_CHOICE)
        self.magic_prompt_strength = float(
            magic_prompt_strength if magic_prompt_strength is not None else 1.0
        )
        self.use_snapback = bool(use_snapback)
        self._last_primary_tensor = None
        self._cached_magic_prompt_state = None
        self.last_expanded_prompt = ""

    def format_ref_tag(self, idx_1based: int) -> str:
        return f"image {int(idx_1based)}"

    def get_magic_prompt_clip_and_state(self):
        if self._cached_magic_prompt_state is None:
            self._cached_magic_prompt_state = resolve_magic_prompt_lora_clip(
                clip=self.clip,
                lora_choice=self.magic_prompt_lora,
                strength_clip=self.magic_prompt_strength,
                backend_id=self.capabilities.backend_id,
            )
        return self._cached_magic_prompt_state

    def expand_magic_prompt(
        self,
        prompt: str,
        imgs: list,
        target_w: int,
        target_h: int,
        seed=None,
    ):
        """Run native `Ideogram46MagicPrompt` on the CLIP-only LoRA clone.
        Matches official `image_ideogram_4_6_image_edit.json` inputs (`image1..`, `width`, `height`,
        `max_length=8192`, `temperature=0.7`, `top_k=20`, `top_p=0.8`).
        Returns (expanded_or_src_str, did_expand: bool)."""
        src = str(prompt or "").strip()
        self.last_expanded_prompt = ""
        if not src:
            return src, False
        # Already a structured JSON caption — pass verbatim without re-expanding
        if src.startswith("{") and src.endswith("}"):
            return src, False
        if not has_comfy_node("Ideogram46MagicPrompt"):
            return src, False

        mp_clip, mp_active, mp_label = self.get_magic_prompt_clip_and_state()
        if not mp_active or mp_clip is None:
            return src, False

        # Official Autogrow slot names in ComfyUI Ideogram46MagicPrompt: image1, image2, ...
        images_dict = {}
        for idx, img_t in enumerate(imgs or []):
            if img_t is not None:
                images_dict[f"image{idx + 1}"] = img_t

        mp_seed = (
            int(seed) & 0x7FFFFFFF
            if seed is not None
            else random.randint(1, 0x7FFFFFFF)
        )
        base_kw = {
            "clip": mp_clip,
            "prompt": src,
            "seed": mp_seed,
            "max_length": 8192,
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.8,
            "width": int(target_w),
            "height": int(target_h),
        }

        strict_kw = dict(base_kw)
        if images_dict:
            strict_kw["images"] = images_dict

        try:
            try:
                res = invoke_comfy_node("Ideogram46MagicPrompt", **strict_kw)
            except TypeError:
                flat_kw = dict(base_kw)
                for k, v in images_dict.items():
                    flat_kw[k] = v
                res = invoke_comfy_node("Ideogram46MagicPrompt", **flat_kw)
            if res and isinstance(res[0], str) and res[0].strip():
                expanded = res[0].strip()
                self.last_expanded_prompt = expanded
                print(
                    f"[ComfyUI-jvXimage-editor] Ideogram46MagicPrompt expanded "
                    f"({mp_label}, seed={mp_seed}, {len(expanded)} chars)"
                )
                return expanded, True
        except Exception as e:
            print(f"[ComfyUI-jvXimage-editor] Ideogram46MagicPrompt skipped ({e}); using raw prompt.")
        return src, False

    def _maybe_expand_magic_prompt(self, prompt: str, imgs: list, target_w: int, target_h: int) -> str:
        expanded, _ = self.expand_magic_prompt(prompt, imgs, target_w, target_h)
        return expanded

    def _encode_text(self, text: str):
        if has_comfy_node("CLIPTextEncode"):
            return invoke_comfy_node("CLIPTextEncode", clip=self.clip, text=text or "")[0]
        tokens = self.clip.tokenize(text or "")
        return self.clip.encode_from_tokens_scheduled(tokens)

    def _prepare_32px_ref_tensors(self, imgs: list, target_w: int, target_h: int) -> list:
        """Stretch every reference image onto the 32px grid (no crop), per official Ideogram 4.6 guide."""
        prepared = []
        max_ref_edge = max(1024, max(int(target_w), int(target_h)))
        for img_i, img_t in enumerate(imgs or []):
            rgb = img_t[:, :, :, :3]
            if rgb.ndim == 4:
                rh_in, rw_in = int(rgb.shape[1]), int(rgb.shape[2])
                if img_i == 0:
                    nh_r, nw_r = int(target_h), int(target_w)
                else:
                    if max(rh_in, rw_in) > max_ref_edge:
                        sc_r = float(max_ref_edge) / float(max(rh_in, rw_in))
                        nh_r = max(64, int(round((rh_in * sc_r) / 32.0)) * 32)
                        nw_r = max(64, int(round((rw_in * sc_r) / 32.0)) * 32)
                    else:
                        nh_r = max(64, int(round(rh_in / 32.0)) * 32)
                        nw_r = max(64, int(round(rw_in / 32.0)) * 32)
                if rh_in != nh_r or rw_in != nw_r:
                    interp_mode = "area" if (rh_in > nh_r or rw_in > nw_r) else "bilinear"
                    kw_i = {"align_corners": False} if interp_mode == "bilinear" else {}
                    rgb = torch.nn.functional.interpolate(
                        rgb.movedim(-1, 1), size=(nh_r, nw_r), mode=interp_mode, **kw_i
                    ).movedim(1, -1).contiguous()
            prepared.append(rgb)
        return prepared

    def encode(
        self,
        prompt: str,
        negative_prompt: str,
        target_w: int,
        target_h: int,
        enc_resolution: int,
        image_list: list,
    ):
        imgs = [im for im in (image_list or []) if im is not None][: self.capabilities.max_ref_images]
        self._last_primary_tensor = imgs[0] if imgs else None

        # 1) Optional MagicPrompt JSON expansion using CLIP-only LoRA clone
        eff_prompt = self._maybe_expand_magic_prompt(prompt or "", imgs, target_w, target_h)

        # 2) Encode caption verbatim with the clean LoRA-free Qwen3-VL-8B CLIP
        positive = self._encode_text(eff_prompt)

        # 3) Encode 32px-snapped reference images via official ReferenceMultiLatent (or ReferenceLatent fallback)
        latent = None
        ref_channels = None
        ref_downscale = None
        if imgs and self.vae is not None:
            prepared_refs = self._prepare_32px_ref_tensors(imgs, target_w, target_h)
            used_multi = False
            if has_comfy_node("ReferenceMultiLatent"):
                rml_imgs = {f"image{i}": t for i, t in enumerate(prepared_refs)}
                for res_arg in ({"resolution": "keep resolution"}, "keep resolution"):
                    try:
                        res = invoke_comfy_node(
                            "ReferenceMultiLatent",
                            positive=positive,
                            resolution=res_arg,
                            vae=self.vae,
                            images=rml_imgs,
                        )
                        if res and res[0] is not None:
                            positive = res[0]
                            if len(res) >= 3 and isinstance(res[2], dict) and "samples" in res[2]:
                                latent = res[2]
                            used_multi = True
                            break
                    except Exception:
                        continue

            if not used_multi and has_comfy_node("ReferenceLatent"):
                for rgb in prepared_refs:
                    ref_samples = self.vae.encode(rgb)
                    if isinstance(ref_samples, torch.Tensor) and ref_samples.ndim >= 4:
                        ref_channels = int(ref_samples.shape[1])
                        est = float(max(int(rgb.shape[1]), int(rgb.shape[2]))) / float(
                            max(1, max(int(ref_samples.shape[-2]), int(ref_samples.shape[-1])))
                        )
                        ref_downscale = min((8, 16, 32), key=lambda c: abs(c - est))
                    positive = invoke_comfy_node(
                        "ReferenceLatent",
                        conditioning=positive,
                        latent={"samples": ref_samples},
                    )[0]

        negative = zero_out_conditioning(positive)

        if latent is None and has_comfy_node("EmptyFlux2LatentImage"):
            try:
                latent = invoke_comfy_node(
                    "EmptyFlux2LatentImage",
                    width=int(target_w),
                    height=int(target_h),
                    batch_size=1,
                )[0]
            except Exception:
                latent = None

        if latent is None:
            ch = ref_channels or get_vae_latent_channels(self.vae, default=128)
            ds = ref_downscale or get_vae_downscale_factor(self.vae, enc_resolution=enc_resolution)
            latent = self.make_empty_latent(
                target_w,
                target_h,
                enc_resolution=enc_resolution,
                channels_override=ch,
                downscale_override=ds,
            )
        return positive, negative, latent

    def _build_ideogram4_sigmas(self, steps: int, target_w: int, target_h: int):
        if not has_comfy_node("Ideogram4Scheduler"):
            return None
        try:
            sigmas = invoke_comfy_node(
                "Ideogram4Scheduler",
                steps=max(1, int(steps)),
                width=int(target_w),
                height=int(target_h),
                mu=float(self.mu),
                std=float(self.std),
                alpha=float(self.alpha),
            )[0]
            return sigmas
        except Exception as e:
            print(f"[ComfyUI-jvXimage-editor] Ideogram4Scheduler fallback to standard scheduler: {e}")
            return None

    def sample_and_decode(
        self,
        positive,
        negative,
        latent,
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
        model_override=None,
        allow_snapback: bool = True,
    ):
        active_model = model_override if model_override is not None else self.model
        sigmas = None if stage_schedule else self._build_ideogram4_sigmas(steps, target_w, target_h)
        decoded, pil_rgb, out_w, out_h = sample_and_decode_latent(
            work_model=active_model,
            vae=self.vae,
            positive=positive,
            negative=negative,
            latent=latent,
            target_w=target_w,
            target_h=target_h,
            enc_resolution=enc_resolution,
            seed=seed,
            steps=steps,
            cfg=1.0,
            sampler_name=sampler_name,
            scheduler=scheduler,
            denoise=denoise,
            force_zero_latent=force_zero_latent,
            stage_schedule=stage_schedule,
            preview_mode=preview_mode,
            preserve_latent_shape=bool(self.capabilities.preserve_latent_shape),
            sigmas=sigmas,
        )

        # Optional native Ideogram46Snapback post-pass (restores unchanged pixels from reference).
        # Automatically bypassed when allow_snapback=False (e.g. 3D Camera Angle viewpoint changes).
        if allow_snapback and self.use_snapback and self._last_primary_tensor is not None and has_comfy_node("Ideogram46Snapback"):
            try:
                ref_t = self._last_primary_tensor[:, :, :, :3]
                if ref_t.ndim == 4 and (int(ref_t.shape[1]) != int(decoded.shape[1]) or int(ref_t.shape[2]) != int(decoded.shape[2])):
                    ref_t = torch.nn.functional.interpolate(
                        ref_t.movedim(-1, 1),
                        size=(int(decoded.shape[1]), int(decoded.shape[2])),
                        mode="bilinear",
                        align_corners=False,
                    ).movedim(1, -1).contiguous()
                snapped = None
                for kw_try in (
                    {"image": decoded, "reference": ref_t},
                    {"edited_image": decoded, "reference_image": ref_t},
                    {"image": decoded, "reference_image": ref_t},
                ):
                    try:
                        snapped = invoke_comfy_node("Ideogram46Snapback", **kw_try)[0]
                        break
                    except TypeError:
                        continue
                if isinstance(snapped, torch.Tensor) and snapped.ndim >= 3:
                    if snapped.ndim == 3:
                        snapped = snapped.unsqueeze(0)
                    decoded = snapped[:1, :, :, :3].detach().cpu().float().clamp(0.0, 1.0).contiguous()
                    pil_rgb = tensor_to_pil_rgba(decoded).convert("RGB")
                    out_w, out_h = pil_rgb.size
            except Exception as e:
                print(f"[ComfyUI-jvXimage-editor] Ideogram46Snapback skipped: {e}")

        return decoded, pil_rgb, int(out_w), int(out_h)
