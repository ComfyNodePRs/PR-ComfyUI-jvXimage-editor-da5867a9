from ..core.utils import invoke_comfy_node
from .base import BackendCapabilities, ImageEditorBackend


class QwenImage21Backend(ImageEditorBackend):
    """Backend adapter for Qwen-Image-2.1 (TextEncodeQwenImage21)."""

    def __init__(self, model, clip, vae):
        super().__init__(
            model=model,
            clip=clip,
            vae=vae,
            capabilities=BackendCapabilities(
                backend_id="qwen21",
                display_name="Qwen-Image-2.1",
                default_steps=8,
                default_draft_steps=3,
                default_draft_scale=0.25,
                default_cfg=1.0,
                default_sampler="euler",
                default_scheduler="simple",
                default_multiple=8,
                default_guide_mode="annotated",
                supports_negative=True,
                supports_regional_cond=True,
                supports_image_tags=True,
                max_ref_images=16,
                min_crop_long=0,
                force_cfg=None,
                preserve_latent_shape=False,
            ),
        )

    def encode(
        self,
        prompt: str,
        negative_prompt: str,
        target_w: int,
        target_h: int,
        enc_resolution: int,
        image_list: list,
    ):
        images_dict = {}
        for idx, img_t in enumerate(image_list or []):
            if img_t is not None:
                images_dict[f"image_{idx + 1}"] = img_t

        base_kw = {
            "clip": self.clip,
            "prompt": prompt or "",
            "negative_prompt": negative_prompt or "",
            "resolution": int(enc_resolution),
            "vae": self.vae,
        }
        strict_kw = dict(base_kw)
        if images_dict:
            strict_kw["images"] = images_dict

        try:
            res = invoke_comfy_node("TextEncodeQwenImage21", **strict_kw)
        except TypeError:
            flat_kw = dict(base_kw)
            for k, v in images_dict.items():
                flat_kw[k] = v
            res = invoke_comfy_node("TextEncodeQwenImage21", **flat_kw)
        if len(res) < 3:
            raise RuntimeError(f"TextEncodeQwenImage21 returned unexpected outputs (len={len(res)}).")
        return res[0], res[1], res[2]
