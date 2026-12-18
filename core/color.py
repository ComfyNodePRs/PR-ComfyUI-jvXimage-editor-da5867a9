import cv2
import numpy as np
from PIL import Image

def normalize_color_grade(cfg) -> dict:
    src = cfg if isinstance(cfg, dict) else {}

    def _num(k, lo, hi, default):
        try:
            v = float(src.get(k, default))
            if not np.isfinite(v):
                v = float(default)
        except Exception:
            v = float(default)
        return max(lo, min(hi, v))

    return {
        "exposure": round(_num("exposure", -2.0, 2.0, 0.0), 2),
        "contrast": int(round(_num("contrast", -100.0, 100.0, 0.0))),
        "highlights": int(round(_num("highlights", -100.0, 100.0, 0.0))),
        "shadows": int(round(_num("shadows", -100.0, 100.0, 0.0))),
        "saturation": int(round(_num("saturation", -100.0, 100.0, 0.0))),
        "temperature": int(round(_num("temperature", -100.0, 100.0, 0.0))),
        "tint": int(round(_num("tint", -100.0, 100.0, 0.0))),
        "gamma": round(_num("gamma", 0.5, 2.0, 1.0), 2),
        "sharpness": int(round(_num("sharpness", 0.0, 100.0, 0.0))),
        "vignette": int(round(_num("vignette", -100.0, 100.0, 0.0))),
    }


def is_color_grade_active(cfg) -> bool:
    if not isinstance(cfg, dict) or cfg.get("enabled") is False:
        return False
    c = normalize_color_grade(cfg)
    return (
        abs(c["exposure"]) > 0.001
        or abs(c["contrast"]) > 0.2
        or abs(c["highlights"]) > 0.2
        or abs(c["shadows"]) > 0.2
        or abs(c["saturation"]) > 0.2
        or abs(c["temperature"]) > 0.2
        or abs(c["tint"]) > 0.2
        or abs(c["gamma"] - 1.0) > 0.001
        or c["sharpness"] > 0.2
        or abs(c["vignette"]) > 0.2
    )


def apply_color_grade_pil(pil_img: Image.Image, cfg: dict) -> Image.Image:
    """Apply non-destructive tone, white-balance, saturation, sharpness, and vignette
    matching the browser real-time canvas preview 1:1. Preserves alpha channel if RGBA."""
    if pil_img is None or not is_color_grade_active(cfg):
        return pil_img

    c = normalize_color_grade(cfg)
    orig_mode = pil_img.mode
    has_alpha = orig_mode == "RGBA"
    if has_alpha:
        arr_full = np.asarray(pil_img, dtype=np.uint8)
        rgb = arr_full[:, :, :3].astype(np.float32) / 255.0
        alpha = arr_full[:, :, 3:4]
    else:
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
        alpha = None

    h, w = rgb.shape[:2]

    if abs(c["exposure"]) > 0.001:
        rgb = rgb * float(2.0 ** c["exposure"])

    if abs(c["temperature"]) > 0.2 or abs(c["tint"]) > 0.2:
        t = c["temperature"] / 100.0
        ti = c["tint"] / 100.0
        gains = np.array(
            [
                max(0.2, 1.0 + t * 0.22 + ti * 0.10),
                max(0.2, 1.0 - ti * 0.16),
                max(0.2, 1.0 - t * 0.22 + ti * 0.10),
            ],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        rgb = rgb * gains

    rgb = np.clip(rgb, 0.0, 1.0)

    if abs(c["highlights"]) > 0.2 or abs(c["shadows"]) > 0.2:
        luma = rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722
        delta = np.zeros_like(luma)
        s_amt = (c["shadows"] / 100.0) * 0.45
        h_amt = (c["highlights"] / 100.0) * 0.45
        if abs(s_amt) > 1e-6:
            sm = 1.0 - luma
            delta += s_amt * (sm * sm) * (1.0 - luma * 0.5)
        if abs(h_amt) > 1e-6:
            delta += h_amt * (luma * luma) * (0.5 + luma * 0.5)
        rgb = np.clip(rgb + delta[:, :, None], 0.0, 1.0)

    if abs(c["contrast"]) > 0.2:
        con_k = 1.0 + (c["contrast"] / 100.0) * (1.2 if c["contrast"] >= 0 else 0.85)
        rgb = np.clip((rgb - 0.5) * con_k + 0.5, 0.0, 1.0)

    if abs(c["gamma"] - 1.0) > 0.001:
        inv_gam = 1.0 / max(0.2, float(c["gamma"]))
        rgb = np.power(np.maximum(rgb, 1e-7), inv_gam)

    if abs(c["saturation"]) > 0.2:
        sat_mul = max(0.0, 1.0 + c["saturation"] / 100.0)
        luma = (rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722)[:, :, None]
        rgb = np.clip(luma + (rgb - luma) * sat_mul, 0.0, 1.0)

    if abs(c["vignette"]) > 0.2 and h >= 2 and w >= 2:
        vig_str = (c["vignette"] / 100.0) * 0.75
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        r2 = np.minimum(1.5, (xs[None, :] ** 2 + ys[:, None] ** 2) * 0.5)
        vf = np.clip(1.0 - vig_str * (r2 * r2), 0.15, 1.65)
        rgb = np.clip(rgb * vf[:, :, None], 0.0, 1.0)

    out_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)

    if c["sharpness"] > 0.2 and h >= 4 and w >= 4:
        amt = (c["sharpness"] / 100.0) * 1.1
        blurred = cv2.GaussianBlur(out_u8.astype(np.float32), (3, 3), 0, borderType=cv2.BORDER_REPLICATE)
        sharp = out_u8.astype(np.float32) + (out_u8.astype(np.float32) - blurred) * amt
        out_u8 = np.clip(np.round(sharp), 0, 255).astype(np.uint8)

    if has_alpha and alpha is not None:
        rgba = np.concatenate([out_u8, alpha], axis=2)
        return Image.fromarray(rgba, mode="RGBA")
    return Image.fromarray(out_u8, mode="RGB")
