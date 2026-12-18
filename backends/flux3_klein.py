import torch

from ..core.utils import (
    get_vae_downscale_factor,
    get_vae_latent_channels,
    has_comfy_node,
    invoke_comfy_node,
    zero_out_conditioning,
)
from .base import BackendCapabilities, ImageEditorBackend


class Flux3KleinBackend(ImageEditorBackend):
    """Backend adapter for FLUX 3 Image Klein (5.6B, Qwen3-VL-4B + FLUX.2 32ch 1/16 VAE).
    - Encodes native 0-1000 [y1, x1, y2, x2] JSON BBox prompts + image 1..N tags via
      CLIPTextEncode + sequential ReferenceLatent + ConditioningZeroOut in a single pass."""

    def __init__(
        self,
        model,
        clip,
        vae,
        guidance: float = 0.0,
    ):
        super().__init__(
            model=model,
            clip=clip,
            vae=vae,
            capabilities=BackendCapabilities(
                backend_id="flux3_klein",
                display_name="FLUX 3 Image Klein",
                default_steps=16,
                default_draft_steps=3,
                default_draft_scale=0.25,
                default_cfg=1.0,
                default_sampler="euler",
                default_scheduler="simple",
                default_multiple=16,
                default_guide_mode="coords",
                supports_negative=False,
                supports_regional_cond=False,
                supports_image_tags=False,
                max_ref_images=10,
                min_crop_long=1024,
                min_long_edge=1024,
                force_cfg=1.0,
                preserve_latent_shape=False,
                use_crop_edit_for_bboxes=False,
                use_json_bbox_prompt=True,
            ),
        )
        self.guidance = float(guidance if guidance is not None else 0.0)

    def format_ref_tag(self, idx_1based: int) -> str:
        return f"image {int(idx_1based)}"

    def _encode_text(self, text: str):
        if has_comfy_node("CLIPTextEncode"):
            cond = invoke_comfy_node("CLIPTextEncode", clip=self.clip, text=text or "")[0]
        else:
            tokens = self.clip.tokenize(text or "")
            cond = self.clip.encode_from_tokens_scheduled(tokens)
        if self.guidance > 0.0 and has_comfy_node("FluxGuidance"):
            cond = invoke_comfy_node("FluxGuidance", conditioning=cond, guidance=float(self.guidance))[0]
        return cond

    def encode(
        self,
        prompt: str,
        negative_prompt: str,
        target_w: int,
        target_h: int,
        enc_resolution: int,
        image_list: list,
    ):
        positive = self._encode_text(prompt or "")

        ref_channels = None
        ref_downscale = None
        imgs = [im for im in (image_list or []) if im is not None][: self.capabilities.max_ref_images]
        if imgs and self.vae is not None and has_comfy_node("ReferenceLatent"):
            max_ref_edge = max(512, max(int(target_w), int(target_h)))
            for img_i, img_t in enumerate(imgs):
                rgb = img_t[:, :, :, :3]
                if rgb.ndim == 4:
                    rh_in, rw_in = int(rgb.shape[1]), int(rgb.shape[2])
                    if img_i == 0:
                        # Lock image 1 (canvas) to the exact generation latent size (target_h, target_w)
                        # so Draft mode (e.g. 0.25x) never suffers RoPE/aspect pixel-shift against empty latent!
                        if rh_in != int(target_h) or rw_in != int(target_w):
                            interp_mode = "area" if (rh_in > int(target_h) or rw_in > int(target_w)) else "bilinear"
                            kw_i = {"align_corners": False} if interp_mode == "bilinear" else {}
                            rgb = torch.nn.functional.interpolate(
                                rgb.movedim(-1, 1), size=(int(target_h), int(target_w)), mode=interp_mode, **kw_i
                            ).movedim(1, -1).contiguous()
                    elif max(rh_in, rw_in) > max_ref_edge:
                        sc_r = float(max_ref_edge) / float(max(rh_in, rw_in))
                        nh_r = max(64, int(round((rh_in * sc_r) / 16.0)) * 16)
                        nw_r = max(64, int(round((rw_in * sc_r) / 16.0)) * 16)
                        rgb = torch.nn.functional.interpolate(
                            rgb.movedim(-1, 1), size=(nh_r, nw_r), mode="area"
                        ).movedim(1, -1).contiguous()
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

        ch = ref_channels or get_vae_latent_channels(self.vae, default=32)
        ds = ref_downscale or get_vae_downscale_factor(self.vae, enc_resolution=enc_resolution)
        latent = self.make_empty_latent(
            target_w,
            target_h,
            enc_resolution=enc_resolution,
            channels_override=ch,
            downscale_override=ds,
        )
        return positive, negative, latent
