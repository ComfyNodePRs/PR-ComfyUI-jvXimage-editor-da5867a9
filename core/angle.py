import hashlib
import inspect
import json
import math
import os
import re

import torch
from PIL import Image

try:
    import comfy.utils
except ImportError:
    comfy = None

from .utils import (
    emit_editor_status,
    get_input_storage_dir,
    pil_to_tensor,
)

try:
    from .utils import has_comfy_node, invoke_comfy_node
except ImportError:
    has_comfy_node = None
    invoke_comfy_node = None

def clamp_angle_for_backend(azimuth: float, elevation: float, distance: float, backend_id: str):
    """Normalize and clamp (azimuth, elevation, distance) to full 360° orbit for ALL backends:
    Azimuth -180..+180 deg, Elevation -60..+90 deg, Distance 0.35..2.50."""
    raw_az = ((float(azimuth or 0.0) % 360.0) + 540.0) % 360.0 - 180.0
    az = max(-180.0, min(180.0, raw_az))
    el = max(-60.0, min(90.0, float(elevation or 0.0)))
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    return az, el, dist


def is_identity_angle(azimuth: float, elevation: float, distance: float) -> bool:
    return (
        abs(float(azimuth or 0.0)) < 1.5
        and abs(float(elevation or 0.0)) < 1.5
        and abs(float(distance if distance is not None else 1.0) - 1.0) < 0.04
    )


def format_angle_shot_label(azimuth: float, elevation: float, distance: float) -> str:
    az_i = int(round(float(azimuth or 0.0)))
    el_i = int(round(float(elevation or 0.0)))
    zoom_pct = int(round((1.0 / max(0.35, float(distance or 1.0))) * 100.0))
    if zoom_pct != 100:
        return f"Az {az_i:+d}° / El {el_i:+d}° / {zoom_pct}%"
    return f"Az {az_i:+d}° / El {el_i:+d}°"


def build_direct_camera_angle_prompt(
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "<image1>",
    background_hint: str = "",
    global_edit_prompt: str = "",
) -> str:
    """Build a strong, spatially explicit, anti-mirroring 3D camera viewpoint transformation prompt
    (native full 360 deg on MiniMax-H3, and unrestricted vertical pitch / zoom on Qwen 2.1 & FLUX 3).
    Convention (Camera Orbit):
      - Positive Azimuth (R +45° / R +90°): Reveals the RIGHT side of the scene (camera orbits to the LEFT looking right).
      - Negative Azimuth (L -45° / L -90°): Reveals the LEFT side of the scene (camera orbits to the RIGHT looking left)."""
    az = float(azimuth or 0.0)
    el = float(elevation or 0.0)
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    abs_az = abs(az)
    # Option 1 (Pan / View Direction convention):
    #   R+ (az >= 0) reveals the RIGHT side of the scene -> physical camera moves to the LEFT looking RIGHT
    #   L- (az < 0)  reveals the LEFT side of the scene  -> physical camera moves to the RIGHT looking LEFT
    side = "left" if az >= 0 else "right"
    opp = "right" if az >= 0 else "left"
    az_i = int(round(abs_az))
    el_i = int(round(el))

    view_parts = []
    spatial_sentences = []
    anti_mirror_clause = ""

    # 1) Horizontal orbit (lead with horizontal rotation + strict non-mirroring spatial lock)
    if abs_az >= 3.0:
        if abs_az < 65.0:
            view_parts.append(f"a {az_i}° camera orbit to the {side} side (front-{side} three-quarter view)")
            spatial_sentences.append(
                f"Move the physical camera {az_i}° to the {side} side of the scene, aiming diagonally toward the {opp} side. "
                f"Rotate the 3D scene perspective by {az_i}° so objects originally on the {side} side of {primary_tag} "
                f"remain on the {side} side of the frame and appear larger in the near foreground, while objects originally on the {opp} side "
                f"remain on the {opp} side of the frame and recede deeper into the background."
            )
        elif abs_az < 118.0:
            view_parts.append(f"a true {az_i}° {side}-side camera position perpendicular to the original view")
            spatial_sentences.append(
                f"Move the physical camera far over to the {side} side of the scene (a full {az_i}° orbit to the {side}) and point it across toward the {opp} side. "
                f"Rotate the entire 3D perspective and scene vanishing point by {az_i}° so objects originally on the {side} side of {primary_tag} "
                f"stay on the {side} side of the frame very close in the near foreground, the central subjects and elements are seen from their {side} flank, "
                f"and objects originally on the {opp} side of {primary_tag} stay on the {opp} side receding into the far background."
            )
        elif abs_az < 158.0:
            view_parts.append(f"a {az_i}° rear-{side} three-quarter view from behind")
            spatial_sentences.append(
                f"Orbit the physical camera {az_i}° around behind the {side} side of the scene, looking diagonally back across from behind. "
                f"Show the rear-{side} backs of the subjects and elements from {primary_tag}, revealing the opposite side and space behind where the original camera stood."
            )
        else:
            view_parts.append("a 180° reverse rear counter-shot view")
            spatial_sentences.append(
                f"Move the physical camera a full 180° to the exact opposite side of the scene, looking straight back toward where the original camera stood. "
                f"Show the back side of every subject and object from {primary_tag}, revealing the opposite side of the environment behind the original camera."
            )

    # 2) Vertical pitch (only mention when non-zero)
    if el >= 72.0:
        view_parts.append(f"a steep {el_i}° top-down bird's-eye overhead angle")
        spatial_sentences.append(
            f"Position the camera high directly overhead and point straight down at {el_i}°, showing the tops of all objects and the ground layout from above."
        )
    elif el >= 38.0:
        view_parts.append(f"a high-angle {el_i}° downward-looking shot")
        spatial_sentences.append(
            f"Raise the camera high above the scene and tilt steeply downward at {el_i}°."
        )
    elif el >= 10.0:
        view_parts.append(f"an elevated {el_i}° downward-angled shot")
        spatial_sentences.append(
            f"Elevate the camera above eye level and tilt downward at {el_i}°."
        )
    elif el <= -35.0:
        view_parts.append(f"a steep {abs(el_i)}° worm's-eye low-angle shot")
        spatial_sentences.append(
            f"Lower the camera close to the ground level and tilt sharply upward at {abs(el_i)}°."
        )
    elif el <= -10.0:
        view_parts.append(f"a low-angle {abs(el_i)}° upward-tilted shot")
        spatial_sentences.append(
            f"Lower the camera below eye level and tilt upward at {abs(el_i)}°."
        )

    # 3) Distance / framing
    if dist <= 0.65:
        view_parts.append("tighter close-up framing")
        spatial_sentences.append("Move the camera much closer to the main subject for tight close-up framing.")
    elif dist <= 0.86:
        view_parts.append("closer medium framing")
        spatial_sentences.append("Move the camera moderately closer to the scene center.")
    elif dist >= 1.45:
        view_parts.append("wide pulled-back establishing framing")
        spatial_sentences.append("Pull the camera far back to capture a much wider view of the surrounding environment.")
    elif dist >= 1.14:
        view_parts.append("slightly wider pulled-back framing")
        spatial_sentences.append("Pull the camera slightly back to widen the field of view.")

    view_summary = " combined with ".join(view_parts) if view_parts else "an updated camera viewpoint"
    strong_reframe = (abs_az >= 20.0) or (abs(el) >= 25.0)
    anti_anchor = (
        f" Do not keep the original flat front-facing framing of {primary_tag}."
        if strong_reframe
        else ""
    )

    spatial_block = (" " + " ".join(spatial_sentences)) if spatial_sentences else ""
    prompt = (
        f"Re-photograph the entire 3D scene from {primary_tag} from a completely new camera position: {view_summary}."
        f"{spatial_block}{anti_mirror_clause}{anti_anchor} "
        f"Maintain the exact same subjects, objects, materials, colors, and lighting as {primary_tag}, "
        f"naturally revealing the surrounding environment from this new 3D camera viewpoint."
    )

    bg = str(background_hint or "").strip().rstrip(".")
    if bg:
        prompt = f"{prompt} Newly revealed background environment: {bg}."
    extra = str(global_edit_prompt or "").strip()
    if extra:
        prompt = f"{prompt} {extra}"
    return prompt.strip()


def build_ideogram46_short_angle_prompt(
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "image 1",
    background_hint: str = "",
    global_edit_prompt: str = "",
) -> str:
    """Build a concise, positive, geometrically consistent camera-angle prompt for Ideogram 4.6 dev
    (`Ideogram46MagicPrompt`). Avoids negative keyword lists (which pollute CFG=1.0 conditioning)
    and avoids 'flat cross-view / cross-section' or 'eliminate vanishing point' phrasing (which
    flattened 1-wall indoor rooms into 2D mirror flips).
    Convention (user-confirmed):
      - R+ (az >= 0): Turn camera RIGHT (`target_side='right'`, `cam_side='left'`) -> camera moves to
        the left side looking straight across toward the right side of `image 1`.
      - L- (az < 0):  Turn camera LEFT (`target_side='left'`, `cam_side='right'`) -> camera moves to
        the right side looking straight across toward the left side of `image 1`."""
    az = float(azimuth or 0.0)
    el = float(elevation or 0.0)
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    abs_az = abs(az)
    target_side = "right" if az >= 0 else "left"
    cam_side = "left" if az >= 0 else "right"
    az_i = int(round(abs_az))
    el_i = int(round(el))
    ref = str(primary_tag or "image 1").strip() or "image 1"

    # 1) Horizontal camera turn + unified 3D perspective geometry (works for both 2-sided streets & 1-wall rooms)
    az_clause = ""
    if abs_az >= 3.0:
        if abs_az < 65.0:
            az_clause = (
                f"Turn the camera {az_i} degrees to the {target_side} in {ref} "
                f"(move the camera toward the {cam_side} side angling diagonally across toward the {target_side} side), "
                f"three-quarter view with the {cam_side} side closer in the near foreground and the {target_side} side "
                f"turned obliquely toward the camera"
            )
        elif abs_az < 118.0:
            view_kind = (
                "perpendicular 90-degree side-angle shot"
                if 80 <= az_i <= 100
                else f"{az_i}-degree lateral side-angle shot"
            )
            az_clause = (
                f"Turn the camera {az_i} degrees to the {target_side} in {ref} into a {view_kind} "
                f"(move the camera to the {cam_side} side looking straight across toward the {target_side} side). "
                f"The original straight-ahead background of {ref} (keeping any rear wall and all items standing along "
                f"it together in their original order from the far corner to the {cam_side} edge) turns onto the "
                f"{cam_side} side in angled side perspective, while the {target_side} side of the scene (or a newly "
                f"revealed matching {target_side} side wall meeting at a corner if not visible in {ref}) faces "
                f"directly toward the camera straight-on horizontally across the frame with the ground or floor "
                f"running horizontally across the foreground"
            )
        elif abs_az < 158.0:
            az_clause = (
                f"Move the camera {az_i} degrees around behind the {cam_side} side of {ref} looking diagonally back "
                f"toward where the original camera stood, rear three-quarter counter-shot with subjects seen from behind"
            )
        else:
            az_clause = (
                f"Move the camera 180 degrees to the opposite side of {ref} looking straight back toward where the "
                f"original camera stood, reverse rear counter-shot with subjects seen from behind and the original "
                f"background now behind the camera"
            )

    # 2) Vertical pitch clause
    el_clause = ""
    if el >= 72.0:
        el_clause = f"top-down {el_i}-degree bird's-eye overhead shot looking straight down"
    elif el >= 38.0:
        el_clause = f"high-angle {el_i}-degree downward shot from above"
    elif el >= 10.0:
        el_clause = f"elevated {el_i}-degree downward-angled shot"
    elif el <= -35.0:
        el_clause = f"low-angle {abs(el_i)}-degree worm's-eye shot looking up from ground level"
    elif el <= -10.0:
        el_clause = f"low-angle {abs(el_i)}-degree upward shot"

    # 3) Distance / framing clause
    dist_clause = ""
    if dist <= 0.65:
        dist_clause = "close-up shot"
    elif dist <= 0.86:
        dist_clause = "closer medium shot"
    elif dist >= 1.45:
        dist_clause = "wide pulled-back shot"
    elif dist >= 1.14:
        dist_clause = "slightly wider shot"

    if az_clause:
        extras_v = [p for p in (el_clause, dist_clause) if p]
        main_s = f"{az_clause}, {', '.join(extras_v)}." if extras_v else f"{az_clause}."
    elif el_clause:
        tail = f", {dist_clause}" if dist_clause else ""
        main_s = f"Change the camera angle in {ref} to a {el_clause}{tail}."
    elif dist_clause:
        main_s = f"Change the camera framing in {ref} to a {dist_clause}."
    else:
        main_s = f"Change the camera angle in {ref}."

    parts = [main_s]
    bg = str(background_hint or "").strip().rstrip(".")
    if bg:
        parts.append(f"{bg}.")
    extra = str(global_edit_prompt or "").strip().rstrip(".")
    if extra:
        parts.append(f"{extra}.")
    return " ".join(parts).strip()


def build_ideogram46_fallback_angle_json(
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "image 1",
    background_hint: str = "",
    global_edit_prompt: str = "",
) -> str:
    """Clean, minimal native-schema `instruction_caption` JSON fallback used ONLY when
    `Ideogram46MagicPrompt` is disabled/unavailable."""
    short_req = build_ideogram46_short_angle_prompt(
        azimuth=azimuth,
        elevation=elevation,
        distance=distance,
        primary_tag=primary_tag,
        background_hint=background_hint,
        global_edit_prompt=global_edit_prompt,
    )
    ref = str(primary_tag or "image 1").strip() or "image 1"
    hli = short_req[0].upper() + short_req[1:] if short_req else f"Change the camera viewpoint of {ref}."
    payload = {
        "instruction_caption": {
            "high_level_instruction": hli,
            "content_change_instructions": [
                {
                    "type": "perspective_shift",
                    "desc": hli,
                }
            ],
            "content_that_stay_the_same": [
                {
                    "type": "style_reference",
                    "desc": f"All subjects, objects, architectural materials, textures, and details from {ref}.",
                }
            ],
            "style_change_instructions": [],
            "style_that_stay_the_same": [
                {
                    "type": "style_reference",
                    "desc": f"The realistic photographic style, natural lighting, and color palette from {ref}.",
                }
            ],
        }
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


_IDEOGRAM_OUTDOOR_ENV_ONLY_RE = re.compile(
    r"\b(?:street|storefronts?|sidewalks?|buildings?|road|urban|trees|utility\s+poles?|sky|landscape|architecture)\b",
    flags=re.IGNORECASE,
)

_IDEOGRAM_INDOOR_OBJ_RE = re.compile(
    r"\b(?:desk|chair|bed|guitar|laptop|lamp|sofa|couch|table|pillow|duvet|rug|person|woman|man|girl|boy)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Ideogram 4.6 dev: 2-Step Clean Qwen3-VL Scene Extraction + 3D Viewpoint Inference
# (VL analysis & text-only 3D view reasoning ON, MagicPrompt LoRA OFF)
#   Step 1 (Image -> Facts): Extract literal 3D inventory + wall attachments (cached by image).
#   Step 1.5 (Python):       Compute exact rigid-body 3D camera projection rules.
#   Step 2 (Text-Only VL):   Reason how the scene looks from the rotated camera (side profiles,
#                            newly revealed surfaces, cropped/out-of-frame items) with ZERO
#                            front-image visual bias, then wrap into native Ideogram 4.6 JSON.
# ---------------------------------------------------------------------------
_IDEOGRAM_VL_SCENE_CACHE = {}
_IDEOGRAM_VL_INFER_CACHE = {}
_IDEOGRAM_VL_BIND_CACHE = {}
_VL_DISK_CACHE_LOADED = False


def _get_vl_disk_cache_path() -> str:
    try:
        return os.path.join(get_input_storage_dir(), "_vl_angle_cache_v1.json")
    except Exception:
        return ""


def _ensure_vl_disk_cache_loaded() -> None:
    global _VL_DISK_CACHE_LOADED
    if _VL_DISK_CACHE_LOADED:
        return
    _VL_DISK_CACHE_LOADED = True
    path = _get_vl_disk_cache_path()
    if not path or not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return
        scenes = data.get("scenes")
        if isinstance(scenes, dict):
            for k, v in scenes.items():
                if (
                    isinstance(k, str)
                    and isinstance(v, (list, tuple))
                    and len(v) == 2
                    and isinstance(v[0], dict)
                    and isinstance(v[1], str)
                ):
                    _IDEOGRAM_VL_SCENE_CACHE[k] = (dict(v[0]), v[1])
        infs = data.get("inferences")
        if isinstance(infs, dict):
            for k, v in infs.items():
                if (
                    isinstance(k, str)
                    and isinstance(v, (list, tuple))
                    and len(v) == 2
                    and isinstance(v[0], dict)
                    and isinstance(v[1], str)
                ):
                    _IDEOGRAM_VL_INFER_CACHE[k] = (dict(v[0]), v[1])
    except Exception as e:
        print(f"[ComfyUI-jvXimage-editor] VL disk cache load skipped: {e}")


def _save_vl_disk_cache() -> None:
    path = _get_vl_disk_cache_path()
    if not path:
        return
    try:
        # Keep most recent 128 scene analyses & 256 viewpoint inferences
        scene_items = list(_IDEOGRAM_VL_SCENE_CACHE.items())[-128:]
        infer_items = list(_IDEOGRAM_VL_INFER_CACHE.items())[-256:]
        payload = {
            "version": 1,
            "scenes": {str(k): [v[0], v[1]] for k, v in scene_items},
            "inferences": {str(k): [v[0], v[1]] for k, v in infer_items if isinstance(k, str)},
        }
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except Exception as e:
        print(f"[ComfyUI-jvXimage-editor] VL disk cache save skipped: {e}")

_VL_FACT_SYSTEM_PROMPT = (
    "You are a concise, strictly factual visual scene analyzer. "
    "List only what is clearly visible in the image. Never invent unseen rooms or objects. "
    "Follow the exact key-value format requested with one line per key."
)

_VL_FACT_USER_PROMPT = (
    "Inspect this image and output ONLY these 10 lines in plain English (short phrases, no markdown, no extra text):\n"
    "SCENE_TYPE: indoor or outdoor\n"
    "SCENE: short scene name (e.g., compact bedroom, Japanese city street)\n"
    "LEFT_ITEMS: comma-separated concrete objects/elements on the left side, noting '(against back wall)' or '(along left wall)' when clear (or none)\n"
    "CENTER_ITEMS: comma-separated concrete objects/elements in the center (or none)\n"
    "RIGHT_ITEMS: comma-separated concrete objects/elements on the right side, noting '(against back wall)' or '(along right wall)' when clear (or none)\n"
    "BACK_WALL: concrete features on the straight-ahead rear wall or distant background (e.g., off-white wall with window blinds, framed poster, corkboard; or distant street buildings)\n"
    "LEFT_WALL: any visible side wall, corner, or storefronts along the left side (even a plain wall beside furniture; or none if completely out of frame)\n"
    "RIGHT_WALL: any visible side wall, corner, or storefronts along the right side (even a plain wall beside furniture; or none if completely out of frame)\n"
    "FLOOR: exact visible floor or ground surface (e.g., warm wooden floor with a green shag rug, gray asphalt road and paved sidewalk)\n"
    "STYLE: photographic style, natural lighting, and color palette"
)


def _vl_filter_kwargs(fn, kwargs: dict) -> dict:
    try:
        sig = inspect.signature(fn)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return dict(kwargs)
        return {k: v for k, v in kwargs.items() if k in sig.parameters}
    except Exception:
        return dict(kwargs)


def _vl_prepare_image_4d(image_tensor: torch.Tensor, max_pixels: int = 560 * 560) -> torch.Tensor:
    t = image_tensor.detach().cpu()
    if t.ndim == 3:
        t = t.unsqueeze(0)
    t = t[:1, :, :, :3].float().clamp(0.0, 1.0)
    bchw = t.movedim(-1, 1)
    total_px = max(224 * 224, int(max_pixels))
    cur_px = max(1, int(bchw.shape[2]) * int(bchw.shape[3]))
    scale_by = math.sqrt(total_px / float(cur_px))
    nh = max(28, int(round((bchw.shape[2] * scale_by) / 28.0)) * 28)
    nw = max(28, int(round((bchw.shape[3] * scale_by) / 28.0)) * 28)
    if comfy is not None and hasattr(comfy, "utils"):
        bchw_scaled = comfy.utils.common_upscale(bchw, nw, nh, "area", "disabled")
    else:
        bchw_scaled = torch.nn.functional.interpolate(bchw, size=(nh, nw), mode="area")
    return bchw_scaled.movedim(1, -1).contiguous()


def _vl_inspect_bound_tokens(tokens) -> tuple:
    if not isinstance(tokens, dict):
        return 0, False
    total_len = 0
    has_embed = False
    for k, v in tokens.items():
        kl = str(k).lower()
        if "image" in kl or "embed" in kl or "pixel" in kl:
            if v:
                has_embed = True
        if isinstance(v, (list, tuple)):
            for chunk in v:
                if isinstance(chunk, (list, tuple)):
                    total_len += len(chunk)
                    for el in chunk:
                        if isinstance(el, dict) or (isinstance(el, (list, tuple)) and len(el) >= 1 and isinstance(el[0], dict)):
                            has_embed = True
    return total_len, has_embed


def _vl_supports_qwen3_think(clip) -> bool:
    try:
        t_th = clip.tokenize("<think></think>")
        n_tok, _ = _vl_inspect_bound_tokens(t_th)
        return n_tok <= 6
    except Exception:
        return True


def _vl_clean_text(raw_text: str) -> str:
    txt = str(raw_text or "")
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE)
    if "<think>" in txt.lower():
        txt = re.sub(r"<think>[\s\S]*$", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<\|[^|>]+?\|>", "", txt)
    txt = txt.replace("```", "").strip()
    return txt


def _vl_is_degenerate(text: str) -> bool:
    s = str(text or "").strip()
    if len(s) < 20:
        return True
    if re.search(r"(.{6,})\1{4,}", s):
        return True
    # Catch symbol/punctuation runaway (e.g., non-VL or incompatible TE clip.generate)
    if re.search(r"(.)\1{12,}", s):
        return True
    alpha_cnt = sum(1 for ch in s if ch.isalpha())
    if alpha_cnt < max(12, int(len(s) * 0.35)):
        return True
    return False


def _vl_image_hash(pil_img: Image.Image, source_cache_key: str = "") -> str:
    """Compute a resolution/multiple-snapping-invariant cache key for the source image.
    Uses `source_cache_key` (derived from active layer paths & transforms) when provided,
    falling back to a quantized 16x16 BOX-averaged perceptual digest immune to 8/16/32px aspect rounding."""
    sk = str(source_cache_key or "").strip()
    if sk:
        return hashlib.sha1(sk.encode("utf-8")).hexdigest()[:20]
    if pil_img is None:
        return "noimg"
    box_filter = getattr(Image.Resampling, "BOX", Image.Resampling.BILINEAR)
    thumb = pil_img.convert("RGB").resize((16, 16), box_filter)
    # Quantize to 16-wide bins (// 16) so 1024x576 vs 1024x584 vs 2048x1152 resampling never misses cache
    q_bytes = bytes(((b + 8) // 16) for b in thumb.tobytes())
    return hashlib.sha1(q_bytes).hexdigest()[:20]


def _adapt_primary_tag_text(text: str, primary_tag: str) -> str:
    s = str(text or "")
    pt = str(primary_tag or "image 1").strip() or "image 1"
    if not s or pt.lower() == "image 1":
        return s
    return re.sub(r"\bimage\s*1\b", pt, s, flags=re.IGNORECASE)


def _vl_chat_generate_single(
    clip,
    user_text: str,
    image_tensor,
    system_prompt: str,
    max_length: int = 320,
    seed: int = 42,
) -> tuple:
    """Run vision-language OR text-only generation directly on the clean Qwen3-VL CLIP encoder
    (without MagicPrompt LoRA). When `image_tensor` is None, runs text-only reasoning with zero
    front-image visual bias. Returns (cleaned_text: str, ok: bool)."""
    if clip is None:
        return "", False

    sys_msg = system_prompt.strip().replace("{", "(").replace("}", ")")
    safe_user = user_text.strip().replace("{", "(").replace("}", ")")
    asst_prefix = (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if _vl_supports_qwen3_think(clip)
        else "<|im_start|>assistant\n"
    )
    chat_tmpl = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{{}}<|im_end|>\n"
        f"{asst_prefix}"
    )
    full_chat_plain = chat_tmpl.replace("{}", safe_user)

    gen_kwargs = (
        _vl_filter_kwargs(
            clip.generate,
            {
                "do_sample": False,
                "max_length": int(max_length),
                "temperature": 0.1,
                "top_p": 0.9,
                "repetition_penalty": 1.05,
                "seed": int(seed) & 0x7FFFFFFF,
            },
        )
        if hasattr(clip, "generate")
        else {}
    )
    dec_kw = _vl_filter_kwargs(clip.decode, {"skip_special_tokens": False}) if hasattr(clip, "decode") else {}

    def _run_gen(tok_obj, label_str: str) -> str:
        try:
            g_ids = clip.generate(tok_obj, **gen_kwargs)
        except Exception:
            try:
                g_ids = clip.generate(tok_obj, do_sample=False, max_length=int(max_length))
            except Exception as e_g:
                print(f"[ComfyUI-jvXimage-editor] Ideogram VL generate failed on {label_str}: {e_g}")
                return ""
        try:
            dec = clip.decode(g_ids, **dec_kw)
        except Exception as e_d:
            print(f"[ComfyUI-jvXimage-editor] Ideogram VL decode failed on {label_str}: {e_d}")
            return ""
        cln = _vl_clean_text(dec)
        if _vl_is_degenerate(cln):
            return ""
        return cln

    # ------------------------------------------------------------------
    # Branch A: Text-only reasoning (`image_tensor is None`)
    # ------------------------------------------------------------------
    if image_tensor is None:
        if hasattr(clip, "generate") and hasattr(clip, "decode"):
            text_cands = [
                (safe_user, {"llama_template": chat_tmpl}, "text_llama_tmpl"),
                (full_chat_plain, {"skip_template": True, "thinking": False}, "text_skip_tmpl"),
                (full_chat_plain, {}, "text_plain"),
            ]
            for c_prompt, c_kw, c_lbl in text_cands:
                try:
                    eff_kw = _vl_filter_kwargs(clip.tokenize, c_kw)
                    tok = clip.tokenize(c_prompt, **eff_kw)
                    out = _run_gen(tok, c_lbl)
                    if out:
                        return out, True
                except Exception:
                    continue
        if has_comfy_node is not None and invoke_comfy_node is not None:
            for node_name in ("TextGenerateV2", "TextGenerate"):
                if not has_comfy_node(node_name):
                    continue
                try:
                    res = invoke_comfy_node(
                        node_name,
                        clip=clip,
                        prompt=full_chat_plain,
                        max_length=int(max_length),
                        do_sample=False,
                        seed=int(seed) & 0x7FFFFFFF,
                    )
                    if res and isinstance(res[0], str):
                        cln = _vl_clean_text(res[0])
                        if not _vl_is_degenerate(cln):
                            return cln, True
                except Exception:
                    continue
        return "", False

    # ------------------------------------------------------------------
    # Branch B: Vision-language extraction (`image_tensor` provided)
    # ------------------------------------------------------------------
    vl_img_4d = _vl_prepare_image_4d(image_tensor, max_pixels=560 * 560)

    def _try_builtin_textgen():
        if has_comfy_node is None or invoke_comfy_node is None:
            return "", False
        for node_name in ("TextGenerateV2", "TextGenerate"):
            if not has_comfy_node(node_name):
                continue
            try:
                res = invoke_comfy_node(
                    node_name,
                    clip=clip,
                    prompt=full_chat_plain,
                    image=vl_img_4d,
                    max_length=int(max_length),
                    do_sample=False,
                    seed=int(seed) & 0x7FFFFFFF,
                )
                if res and isinstance(res[0], str):
                    cln = _vl_clean_text(res[0])
                    if not _vl_is_degenerate(cln):
                        return cln, True
            except Exception:
                continue
        return "", False

    if not hasattr(clip, "generate") or not hasattr(clip, "decode"):
        return _try_builtin_textgen()

    pic_pad = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"
    raw_pad = "<|vision_start|><|image_pad|><|vision_end|>"
    full_chat_pic = chat_tmpl.replace("{}", f"{pic_pad}\n{safe_user}")
    full_chat_raw = chat_tmpl.replace("{}", f"{raw_pad}\n{safe_user}")

    candidates = [
        (f"{pic_pad}\n{safe_user}", {"images": [vl_img_4d], "llama_template": chat_tmpl}, "llama_tmpl+pic_pad"),
        (f"{raw_pad}\n{safe_user}", {"images": [vl_img_4d], "llama_template": chat_tmpl}, "llama_tmpl+raw_pad"),
        (f"<image1>\n{safe_user}", {"images": [vl_img_4d], "llama_template": chat_tmpl}, "llama_tmpl+image1"),
        (full_chat_pic, {"images": [vl_img_4d], "skip_template": True, "thinking": False}, "skip_tmpl+images+pic_pad"),
        (full_chat_raw, {"images": [vl_img_4d], "skip_template": True, "thinking": False}, "skip_tmpl+images+raw_pad"),
        (full_chat_plain, {"images": [vl_img_4d], "skip_template": True, "thinking": False}, "skip_tmpl+images+plain"),
        (full_chat_pic, {"image": vl_img_4d, "skip_template": True, "thinking": False}, "skip_tmpl+image+pic_pad"),
        (full_chat_plain, {"image": vl_img_4d, "skip_template": True, "thinking": False}, "skip_tmpl+image+plain"),
    ]

    clip_id = id(getattr(clip, "tokenizer", clip))
    pref_idx = _IDEOGRAM_VL_BIND_CACHE.get(clip_id)
    tried = set()

    if pref_idx is not None and 0 <= pref_idx < len(candidates):
        tried.add(pref_idx)
        c_prompt, c_kw, c_lbl = candidates[pref_idx]
        try:
            eff_kw = _vl_filter_kwargs(clip.tokenize, c_kw)
            if "images" in eff_kw or "image" in eff_kw:
                tok = clip.tokenize(c_prompt, **eff_kw)
                c_len, c_emb = _vl_inspect_bound_tokens(tok)
                if c_emb or c_len >= 16:
                    out = _run_gen(tok, c_lbl)
                    if out:
                        return out, True
        except Exception:
            pass
        _IDEOGRAM_VL_BIND_CACHE.pop(clip_id, None)

    base_len, base_emb = 0, False
    try:
        t_base = clip.tokenize(safe_user, llama_template=chat_tmpl)
        base_len, base_emb = _vl_inspect_bound_tokens(t_base)
    except Exception:
        pass

    for c_idx, (c_prompt, c_kw, c_lbl) in enumerate(candidates):
        if c_idx in tried:
            continue
        try:
            eff_kw = _vl_filter_kwargs(clip.tokenize, c_kw)
            if "images" not in eff_kw and "image" not in eff_kw:
                continue
            tok = clip.tokenize(c_prompt, **eff_kw)
            c_len, c_emb = _vl_inspect_bound_tokens(tok)
            if (c_emb and not base_emb) or (c_len >= base_len + 16):
                out = _run_gen(tok, c_lbl)
                if out:
                    _IDEOGRAM_VL_BIND_CACHE[clip_id] = c_idx
                    print(f"[ComfyUI-jvXimage-editor] Ideogram VL scene extract OK via {c_lbl} ({len(out)} chars)")
                    return out, True
        except Exception:
            continue

    return _try_builtin_textgen()


def _parse_vl_scene_facts(raw_text: str) -> dict:
    """Parse structured KEY: value lines from VL scene extraction into a normalized dict."""
    facts = {
        "scene_type": "",
        "scene": "",
        "left_items": "",
        "center_items": "",
        "right_items": "",
        "back_wall": "",
        "left_wall": "",
        "right_wall": "",
        "floor": "",
        "style": "",
    }
    key_map = {
        "scene_type": "scene_type",
        "type": "scene_type",
        "scene": "scene",
        "left_items": "left_items",
        "left": "left_items",
        "center_items": "center_items",
        "center": "center_items",
        "right_items": "right_items",
        "right": "right_items",
        "back_wall": "back_wall",
        "rear_wall": "back_wall",
        "background": "back_wall",
        "left_wall": "left_wall",
        "left_side_wall": "left_wall",
        "right_wall": "right_wall",
        "right_side_wall": "right_wall",
        "floor": "floor",
        "ground": "floor",
        "style": "style",
    }
    none_vals = {"none", "n/a", "na", "not visible", "no", "nothing", "unknown", "-", ""}

    for line in str(raw_text or "").splitlines():
        ln = line.strip().lstrip("-*• ").strip()
        if ":" not in ln:
            continue
        k_raw, v_raw = ln.split(":", 1)
        k_norm = re.sub(r"[^a-z_]+", "_", k_raw.strip().lower()).strip("_")
        dst_k = key_map.get(k_norm)
        if not dst_k:
            continue
        v_clean = v_raw.strip().strip(".").strip()
        if v_clean.lower() in none_vals:
            v_clean = ""
        facts[dst_k] = v_clean

    st = facts["scene_type"].lower()
    if "outdoor" in st or "exterior" in st or "street" in st:
        facts["scene_type"] = "outdoor"
    elif "indoor" in st or "interior" in st or "room" in st:
        facts["scene_type"] = "indoor"
    else:
        combined = f"{facts['scene']} {facts['floor']} {facts['left_items']} {facts['center_items']} {facts['right_items']} {facts['back_wall']}"
        if _IDEOGRAM_OUTDOOR_ENV_ONLY_RE.search(combined) and not _IDEOGRAM_INDOOR_OBJ_RE.search(combined):
            facts["scene_type"] = "outdoor"
        else:
            facts["scene_type"] = "indoor"

    for wk in ("left_wall", "right_wall", "back_wall"):
        wv = facts[wk].lower()
        if wv.startswith("none") or "not visible" in wv or "no side wall" in wv or "only the back wall" in wv:
            facts[wk] = ""

    return facts


def get_cached_vl_scene_facts(source_pil: Image.Image, source_cache_key: str = ""):
    """Return cached (facts_dict, raw_text) from RAM or persistent disk cache if available, else None."""
    _ensure_vl_disk_cache_loaded()
    keys_to_try = []
    if str(source_cache_key or "").strip():
        keys_to_try.append("v6_" + _vl_image_hash(source_pil, source_cache_key=source_cache_key))
    if source_pil is not None:
        img_k = "v6_" + _vl_image_hash(source_pil, source_cache_key="")
        if img_k not in keys_to_try:
            keys_to_try.append(img_k)
    for k in keys_to_try:
        cached = _IDEOGRAM_VL_SCENE_CACHE.get(k)
        if cached is not None:
            return dict(cached[0]), cached[1]
    return None


def extract_ideogram46_scene_facts_vl(
    clip,
    source_pil: Image.Image,
    image_tensor: torch.Tensor = None,
    seed: int = 42,
    source_cache_key: str = "",
):
    """Extract factual 3D scene inventory using clean Qwen3-VL (cached in RAM + persistent disk JSON
    until the target image actually changes). Returns (facts_dict_or_None, raw_text_str)."""
    hit = get_cached_vl_scene_facts(source_pil, source_cache_key=source_cache_key)
    if hit is not None:
        return hit

    if clip is None or source_pil is None:
        return None, ""
    if image_tensor is None:
        ow0, oh0 = source_pil.size
        vl_max_edge = 1024
        if max(ow0, oh0) > vl_max_edge:
            sc_vl = float(vl_max_edge) / float(max(ow0, oh0))
            vl_pil = source_pil.resize(
                (max(64, int(round(ow0 * sc_vl))), max(64, int(round(oh0 * sc_vl)))),
                Image.Resampling.LANCZOS,
            )
        else:
            vl_pil = source_pil
        image_tensor = pil_to_tensor(vl_pil)

    raw_txt, ok = _vl_chat_generate_single(
        clip=clip,
        user_text=_VL_FACT_USER_PROMPT,
        image_tensor=image_tensor,
        system_prompt=_VL_FACT_SYSTEM_PROMPT,
        max_length=360,
        seed=seed,
    )
    if not ok or not raw_txt:
        return None, ""
    facts = _parse_vl_scene_facts(raw_txt)
    if not any(facts[k] for k in ("scene", "left_items", "center_items", "right_items", "floor")):
        return None, raw_txt

    if len(_IDEOGRAM_VL_SCENE_CACHE) >= 128:
        oldest_k = next(iter(_IDEOGRAM_VL_SCENE_CACHE))
        _IDEOGRAM_VL_SCENE_CACHE.pop(oldest_k, None)

    img_k = "v6_" + _vl_image_hash(source_pil, source_cache_key="")
    _IDEOGRAM_VL_SCENE_CACHE[img_k] = (dict(facts), raw_txt)
    if str(source_cache_key or "").strip():
        sk_k = "v6_" + _vl_image_hash(source_pil, source_cache_key=source_cache_key)
        _IDEOGRAM_VL_SCENE_CACHE[sk_k] = (dict(facts), raw_txt)
    _save_vl_disk_cache()
    return facts, raw_txt


def _join_unique_phrases(phrases: list) -> str:
    seen = set()
    out = []
    for p in phrases:
        s = str(p or "").strip().strip(",.")
        if not s:
            continue
        k = s.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(s)
    return ", ".join(out)


def _build_ideogram46_3d_projection_guide(
    facts: dict,
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "image 1",
) -> str:
    """Compute exact, rigid-body 3D spatial projection rules for Step 2 text-only reasoning.
    Convention (user-confirmed):
      - R+ (az >= 0): camera moves to the LEFT side looking across toward the RIGHT side.
      - L- (az < 0):  camera moves to the RIGHT side looking across toward the LEFT side."""
    az = float(azimuth or 0.0)
    el = float(elevation or 0.0)
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    abs_az = abs(az)
    az_i = int(round(abs_az))
    el_i = int(round(el))
    target_side = "right" if az >= 0 else "left"
    cam_side = "left" if az >= 0 else "right"
    is_outdoor = (str(facts.get("scene_type") or "").lower() == "outdoor")
    target_wall = str(facts.get("right_wall" if target_side == "right" else "left_wall") or "").strip()
    cam_items = str(facts.get("left_items" if cam_side == "left" else "right_items") or "").strip()

    lines = []
    if abs_az < 3.0:
        lines.append(f"- Horizontal angle: keep original 0-degree front horizontal orientation from {primary_tag}.")
    elif abs_az < 65.0:
        lines.append(
            f"- Camera moves {az_i} degrees toward the {cam_side} side looking diagonally across toward the {target_side} side (three-quarter view)."
        )
        lines.append(
            f"- Items originally on the {cam_side} side move closer into the near-{cam_side} foreground; the original back wall and central items angle obliquely toward the {cam_side}; "
            f"the {target_side} side turns obliquely toward the camera."
        )
    elif abs_az < 118.0:
        target_items = str(facts.get("right_items" if target_side == "right" else "left_items") or "").strip()
        center_items = str(facts.get("center_items") or "").strip()
        back_wall = str(facts.get("back_wall") or "").strip()
        lines.append(
            f"- Full {az_i}-degree lateral turn to the {target_side}: the camera physically stands on the {cam_side} side looking perpendicularly straight across toward the {target_side} side."
        )
        if is_outdoor:
            facade_desc = _join_unique_phrases([target_wall, target_items]) or f"the {target_side} side of the scene"
            lines.append(
                f"- FULL-WIDTH STRAIGHT-ON ELEVATION ({target_side.upper()} SIDE): Because this is an open outdoor scene rotated a full {az_i} degrees, "
                f"the camera looks straight across perpendicular to the original direction directly at {facade_desc}. "
                f"The {facade_desc} now faces COMPLETELY FLAT and PARALLEL straight-on across the ENTIRE width of the frame from far-left to far-right (architectural front-on elevation view, zero diagonal street corridor)."
            )
            lines.append(
                f"- COMPLETELY OUT OF FRAME (NO DOWN-THE-STREET VANISHING POINT): The original distant straight-ahead background ({back_wall or 'distant corridor/horizon'}) "
                f"is now 90 degrees off to the {cam_side} and COMPLETELY OUT OF FRAME, and the original {cam_side} side ({cam_items or f'{cam_side} sidewalk/buildings'}) is BEHIND the camera and COMPLETELY OUT OF FRAME. "
                f"Do NOT show any receding diagonal street, down-the-street vanishing point, or {cam_side}-side structures in VIEW_DESC, and EXCLUDE distant background and {cam_side}-side items from VISIBLE_OBJECTS."
            )
            lines.append(
                f"- HORIZONTAL FOREGROUND ROAD / GROUND: The visible ground/road/curb runs STRICTLY HORIZONTALLY left-to-right parallel to the bottom edge of the frame across the entire lower foreground."
            )
        else:
            depth_order_note = ""
            if target_items and center_items:
                depth_order_note = (
                    f" STRICT DEPTH ORDER ALONG THE RECEDING {cam_side.upper()} WALL (FAR -> NEAR): "
                    f"{target_items} (originally on the {target_side} of {primary_tag}) sits DEEPEST at the far-{cam_side} corner BEYOND {center_items}; "
                    f"{center_items} sits CLOSER in the middle along the {cam_side} wall in front of {target_items}; "
                    f"and {cam_items or 'the near camera side'} is CLOSEST to the camera at the near-{cam_side} foreground. "
                    f"NEVER swap {target_items} to the near-{cam_side} side of {center_items} and NEVER omit {target_items}!"
                )
            lines.append(
                f"- RECEDING {cam_side.upper()} SIDE OF THE NEW FRAME: The entire original straight-ahead back wall/background of {primary_tag} "
                f"(including all items originally pushed against or mounted on that back wall) now recedes steeply along the {cam_side} side of the frame in strict {cam_side}-side profile "
                f"— describe how each major object looks from its {cam_side} side edge/profile (NEVER facing straight-on toward the camera and NEVER horizontally mirrored).{depth_order_note}"
            )
        if is_outdoor:
            pass
        elif target_items and not is_outdoor:
            wall_desc = f"the {target_side} wall ({target_wall})" if target_wall else f"the newly revealed matching {target_side} wall"
            lines.append(
                f"- STRAIGHT-ON FAR BACKGROUND ({target_side.upper()} WALL) & WALL-ATTACHMENT RULE: {wall_desc} now forms the open far background facing directly straight-on across the frame, "
                f"meeting the receding {cam_side} wall at a 90-degree corner on the far-{cam_side}. "
                f"Check what {target_items} actually touches in the inventory: "
                f"(A) If {target_items} stands against the original BACK WALL (e.g., an instrument on a stand, small shelf, or floor lamp placed against the back wall), it MUST stay attached to the receding {cam_side} wall near the far-{cam_side} corner in {cam_side}-side profile — NEVER move it onto the far {target_side} wall facing straight-on! "
                f"(B) Only if {target_items} extends along the {target_side} side wall (e.g., a bed or sofa running along the {target_side} wall) should it appear broadside in front of the far {target_side} wall. "
                f"CRITICAL: The {target_side} wall is ALWAYS the far background behind the furniture — NEVER a foreground partition wall blocking the room."
            )
        elif target_wall:
            lines.append(
                f"- STRAIGHT-ON FAR BACKGROUND ({target_side.upper()} WALL): The {target_side} wall ({target_wall}) now forms the open far background facing directly straight-on across the frame, "
                f"meeting the receding {cam_side} wall at a 90-degree corner on the far-{cam_side}. NEVER place a foreground partition wall blocking the room."
            )
        else:
            lines.append(
                f"- STRAIGHT-ON FAR BACKGROUND ({target_side.upper()} SIDE): Because the {target_side} side boundary was out of frame in {primary_tag}, a newly revealed matching {target_side} "
                f"{'side of the environment' if is_outdoor else 'plain wall matching the room wall material and trim (no extra invented windows or clutter)'} "
                f"now forms the open far background facing directly straight-on across the {target_side} and center of the frame, meeting the receding {cam_side} wall at a 90-degree corner."
            )
        if cam_items and not is_outdoor:
            lines.append(
                f"- NEAR-{cam_side.upper()} FOREGROUND / OUT-OF-FRAME: Because the camera is positioned right at the {cam_side} side, items originally on the {cam_side} ({cam_items}) "
                f"are now immediately beside or behind the camera — either only a small edge is closely cropped at the bottom-{cam_side} foreground or they are out of frame behind the camera. "
                f"Do NOT keep {cam_items} sitting fully visible in their original front-view spot, and EXCLUDE out-of-frame items from VISIBLE_OBJECTS."
            )
        if not is_outdoor:
            lines.append(
                f"- FLOOR / GROUND: The visible floor/ground runs strictly horizontally left-to-right across the lower foreground."
            )
    elif abs_az < 158.0:
        lines.append(
            f"- Rear three-quarter counter-shot ({az_i} degrees): camera orbits behind the {cam_side} side looking diagonally back toward where the original camera stood."
        )
        lines.append(
            f"- Original back wall is behind/beside the camera and out of the far background; central and {target_side}-side items are seen from behind in rear three-quarter view; "
            f"a matching newly revealed opposite side opens up across the background. Never mirror-flip the front view."
        )
    else:
        lines.append(
            f"- Full 180-degree reverse counter-shot: camera stands at the original back looking 180 degrees straight back toward where the original camera stood."
        )
        lines.append(
            f"- Original back wall is completely behind the camera and out of frame; left and right sides swap; subjects/furniture are seen strictly from behind; "
            f"a matching newly revealed opposite side appears across the background. Never mirror-flip the front view."
        )

    if el >= 72.0:
        lines.append(f"- Vertical pitch: steep {el_i}-degree top-down bird's-eye overhead shot looking straight down.")
    elif el >= 38.0:
        lines.append(f"- Vertical pitch: high-angle {el_i}-degree downward shot from above.")
    elif el >= 10.0:
        lines.append(f"- Vertical pitch: elevated {el_i}-degree downward-angled shot.")
    elif el <= -35.0:
        lines.append(f"- Vertical pitch: steep {abs(el_i)}-degree worm's-eye low-angle shot looking sharply upward.")
    elif el <= -10.0:
        lines.append(f"- Vertical pitch: low-angle {abs(el_i)}-degree upward shot.")
    else:
        lines.append("- Vertical pitch: eye-level horizontal pitch matching image 1.")

    if dist <= 0.65:
        lines.append("- Framing: tight close-up shot.")
    elif dist <= 0.86:
        lines.append("- Framing: closer medium shot.")
    elif dist >= 1.45:
        lines.append("- Framing: wide pulled-back shot.")
    elif dist >= 1.14:
        lines.append("- Framing: slightly wider shot.")
    else:
        lines.append("- Framing: natural full-scene framing matching the camera focal length of image 1.")

    return "\n".join(lines)


def _parse_vl_inferred_view(raw_text: str) -> dict:
    """Parse HLI / VIEW_DESC / VISIBLE_OBJECTS lines returned by Step 2 text-only VL reasoning."""
    out = {"hli": "", "view_desc": "", "visible_objects": ""}
    cur_key = None
    buf = {"hli": [], "view_desc": [], "visible_objects": []}
    key_map = {
        "hli": "hli",
        "high_level_instruction": "hli",
        "summary": "hli",
        "view_desc": "view_desc",
        "description": "view_desc",
        "rotated_view": "view_desc",
        "desc": "view_desc",
        "visible_objects": "visible_objects",
        "visible_items": "visible_objects",
        "objects": "visible_objects",
    }
    for line in str(raw_text or "").splitlines():
        ln = line.strip().lstrip("-*• ").strip()
        if not ln:
            continue
        matched = False
        if ":" in ln:
            k_raw, v_raw = ln.split(":", 1)
            k_norm = re.sub(r"[^a-z_]+", "_", k_raw.strip().lower()).strip("_")
            if k_norm in key_map:
                cur_key = key_map[k_norm]
                val = v_raw.strip().strip('"').strip()
                if val:
                    buf[cur_key].append(val)
                matched = True
        if not matched and cur_key is not None:
            buf[cur_key].append(ln)

    for k in out:
        val = " ".join(buf[k]).strip()
        if k == "visible_objects" and val.lower() in ("none", "n/a", "na", "-"):
            val = ""
        out[k] = val
    return out


def _make_vl_infer_cache_keys(
    source_pil: Image.Image,
    source_cache_key: str,
    azimuth: float,
    elevation: float,
    distance: float,
    background_hint: str,
    global_edit_prompt: str,
) -> list:
    az_i = int(round(float(azimuth or 0.0)))
    el_i = int(round(float(elevation or 0.0)))
    dist_r = round(max(0.35, min(2.50, float(distance if distance is not None else 1.0))), 2)
    bg_clean = str(background_hint or "").strip()
    g_clean = str(global_edit_prompt or "").strip()
    suffix = f"|az={az_i}|el={el_i}|d={dist_r}|bg={bg_clean}|g={g_clean}"
    keys = []
    if str(source_cache_key or "").strip():
        keys.append("v7_" + _vl_image_hash(source_pil, source_cache_key=source_cache_key) + suffix)
    if source_pil is not None:
        ik = "v7_" + _vl_image_hash(source_pil, source_cache_key="") + suffix
        if ik not in keys:
            keys.append(ik)
    if not keys:
        keys.append("v7_noimg" + suffix)
    return keys


def get_cached_vl_rotated_view(
    source_pil: Image.Image,
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "image 1",
    background_hint: str = "",
    global_edit_prompt: str = "",
    source_cache_key: str = "",
):
    _ensure_vl_disk_cache_loaded()
    for ck in _make_vl_infer_cache_keys(
        source_pil, source_cache_key, azimuth, elevation, distance, background_hint, global_edit_prompt
    ):
        cached = _IDEOGRAM_VL_INFER_CACHE.get(ck)
        if cached is not None:
            p_dict = {k: _adapt_primary_tag_text(v, primary_tag) for k, v in cached[0].items()}
            return p_dict, _adapt_primary_tag_text(cached[1], primary_tag)
    return None


def infer_ideogram46_rotated_view_vl(
    clip,
    source_pil: Image.Image,
    facts: dict,
    vl_raw_facts: str,
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "image 1",
    background_hint: str = "",
    global_edit_prompt: str = "",
    seed: int = 42,
    source_cache_key: str = "",
):
    """Step 2 (Text-Only Qwen3-VL, image_tensor=None): Given the extracted 3D scene inventory
    and rigid-body 3D projection guide, infer how the scene concretely looks from the new camera
    angle. Cached in RAM + persistent disk JSON and shared across all backends."""
    if not facts:
        return None, ""

    hit = get_cached_vl_rotated_view(
        source_pil=source_pil,
        azimuth=azimuth,
        elevation=elevation,
        distance=distance,
        primary_tag=primary_tag,
        background_hint=background_hint,
        global_edit_prompt=global_edit_prompt,
        source_cache_key=source_cache_key,
    )
    if hit is not None:
        return hit

    if clip is None:
        return None, ""

    bg_clean = str(background_hint or "").strip()
    g_clean = str(global_edit_prompt or "").strip()
    canon_tag = "image 1"

    proj_guide = _build_ideogram46_3d_projection_guide(
        facts=facts,
        azimuth=azimuth,
        elevation=elevation,
        distance=distance,
        primary_tag=canon_tag,
    )
    extra_lines = []
    if bg_clean:
        extra_lines.append(f"- User environment hint for newly revealed areas: {bg_clean}")
    if g_clean:
        extra_lines.append(f"- Additional edit request: {g_clean}")
    extra_block = ("\n" + "\n".join(extra_lines)) if extra_lines else ""

    sys_prompt = (
        "You are an expert 3D cinematographer and spatial reasoning assistant. "
        "Given a front-view scene inventory and exact 3D camera rotation rules, infer vividly and accurately "
        "how the same rigid 3D scene looks from the new camera position. "
        "Never mirror-flip the original view, never relocate furniture to a different wall, and never keep "
        "behind-camera items fully visible in front of the camera. Follow the exact 3-line output format."
    )

    user_prompt = (
        f"Original Scene Inventory ({canon_tag}):\n{vl_raw_facts.strip()}\n\n"
        f"Exact 3D Camera Rotation Geometry:\n{proj_guide}{extra_block}\n\n"
        f"Infer what the photograph looks like from this new camera viewpoint and output ONLY these 3 lines in plain English (no markdown, no bullet points):\n"
        f"HLI: One concise sentence summarizing the camera viewpoint change of the scene from {canon_tag}.\n"
        f"VIEW_DESC: Two to three concrete, visual sentences describing the exact rotated view — explicitly state the exact placement and side/broadside orientation of EVERY major visible piece of furniture/object from VISIBLE_OBJECTS (never omit a visible bed, desk, or main subject from VIEW_DESC), "
        f"state which wall/surface forms the open far background facing straight-on (never a foreground partition blocking the room), "
        f"how the original back wall and its objects appear in steep side or rear profile on the designated side, "
        f"which near-camera objects are cropped or out of frame behind the camera, and how the floor/ground runs across the bottom foreground.\n"
        f"VISIBLE_OBJECTS: Comma-separated list of ONLY the 3 to 6 primary concrete physical objects clearly visible in this NEW rotated view (include main visible furniture/items along the receding wall and far side, omit items behind the camera, and never list bare wall names like 'left wall')."
    )

    raw_out, ok = _vl_chat_generate_single(
        clip=clip,
        user_text=user_prompt,
        image_tensor=None,
        system_prompt=sys_prompt,
        max_length=380,
        seed=seed,
    )
    if not ok or not raw_out:
        return None, ""

    parsed = _parse_vl_inferred_view(raw_out)
    if len(parsed.get("view_desc", "")) < 40:
        return None, raw_out

    if len(_IDEOGRAM_VL_INFER_CACHE) >= 256:
        oldest_ik = next(iter(_IDEOGRAM_VL_INFER_CACHE))
        _IDEOGRAM_VL_INFER_CACHE.pop(oldest_ik, None)
    for ck in _make_vl_infer_cache_keys(
        source_pil, source_cache_key, azimuth, elevation, distance, bg_clean, g_clean
    ):
        _IDEOGRAM_VL_INFER_CACHE[ck] = (dict(parsed), raw_out)
    _save_vl_disk_cache()
    p_adapted = {k: _adapt_primary_tag_text(v, primary_tag) for k, v in parsed.items()}
    return p_adapted, _adapt_primary_tag_text(raw_out, primary_tag)


def build_ideogram46_vl_direct_angle_json(
    facts: dict,
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "image 1",
    background_hint: str = "",
    global_edit_prompt: str = "",
    inferred_view: dict = None,
) -> str:
    """Build an official Ideogram 4.6 `instruction_caption` JSON from VL-extracted scene facts
    and (when available) Step 2 text-only 3D viewpoint reasoning — without MagicPrompt LoRA.
    - Uses Step 2 inferred HLI, VIEW_DESC, and VISIBLE_OBJECTS when present so side profiles,
      newly revealed walls, and cropped/out-of-frame objects are accurately described.
    - Indoor scenes keep ONLY visible primary objects in `object_reference:object_same` so
      out-of-frame behind-camera objects never lock the camera at 0 degrees.
    - Outdoor street/landscape scenes use `style_reference` so 2D layouts rotate freely."""
    az = float(azimuth or 0.0)
    el = float(elevation or 0.0)
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    abs_az = abs(az)
    az_i = int(round(abs_az))
    el_i = int(round(el))
    target_side = "right" if az >= 0 else "left"
    cam_side = "left" if az >= 0 else "right"
    ref = str(primary_tag or "image 1").strip() or "image 1"

    is_outdoor = (str(facts.get("scene_type") or "").lower() == "outdoor")
    scene_name = str(facts.get("scene") or ("street scene" if is_outdoor else "room")).strip()
    if scene_name.lower().startswith(("a ", "an ", "the ")):
        scene_the = re.sub(r"^(?:a|an|the)\s+", "the ", scene_name, flags=re.IGNORECASE)
    else:
        scene_the = f"the {scene_name}"

    left_items = str(facts.get("left_items") or "").strip()
    center_items = str(facts.get("center_items") or "").strip()
    right_items = str(facts.get("right_items") or "").strip()
    back_wall = str(facts.get("back_wall") or "").strip()
    left_wall = str(facts.get("left_wall") or "").strip()
    right_wall = str(facts.get("right_wall") or "").strip()
    floor_desc = str(facts.get("floor") or ("paved street and sidewalk" if is_outdoor else "floor")).strip()
    floor_the = floor_desc if floor_desc.lower().startswith("the ") else f"the {floor_desc}"
    style_desc = str(facts.get("style") or "realistic photographic style, natural lighting, and color palette").strip()
    style_the = (style_desc[0].upper() + style_desc[1:]) if style_desc.lower().startswith("the ") else f"The {style_desc}"

    # Prefer Step 2 VL-inferred 3D view description when available
    inf_hli = str((inferred_view or {}).get("hli") or "").strip()
    inf_desc = str((inferred_view or {}).get("view_desc") or "").strip()
    inf_vis = str((inferred_view or {}).get("visible_objects") or "").strip()

    el_clause_hli = ""
    if el >= 72.0:
        el_clause_hli = f"a top-down {el_i}-degree bird's-eye overhead angle"
    elif el >= 38.0:
        el_clause_hli = f"a high-angle {el_i}-degree downward angle"
    elif el >= 10.0:
        el_clause_hli = f"an elevated {el_i}-degree downward angle"
    elif el <= -35.0:
        el_clause_hli = f"a low-angle {abs(el_i)}-degree worm's-eye angle"
    elif el <= -10.0:
        el_clause_hli = f"a low-angle {abs(el_i)}-degree upward angle"

    dist_clause_hli = ""
    if dist <= 0.65:
        dist_clause_hli = "closer close-up framing"
    elif dist <= 0.86:
        dist_clause_hli = "closer medium framing"
    elif dist >= 1.45:
        dist_clause_hli = "wide pulled-back framing"
    elif dist >= 1.14:
        dist_clause_hli = "slightly wider framing"

    hli_extras = [x for x in (el_clause_hli, dist_clause_hli) if x]
    hli_tail = f", with {', '.join(hli_extras)}" if hli_extras else ""

    if abs_az >= 3.0:
        if abs_az < 65.0:
            det_hli = f"Shift the camera viewpoint {az_i} degrees to the {target_side} to capture a three-quarter view of {scene_the} from {ref}{hli_tail}."
        elif abs_az < 118.0:
            det_hli = f"Shift the camera viewpoint {az_i} degrees to the {target_side} (positioned on the {cam_side} looking straight across toward the {target_side} side) to capture a perpendicular side view of {scene_the} from {ref}{hli_tail}."
        elif abs_az < 158.0:
            det_hli = f"Move the camera {az_i} degrees around behind the {cam_side} side of {scene_the} from {ref} to capture a rear three-quarter counter-shot{hli_tail}."
        else:
            det_hli = f"Move the camera 180 degrees to the opposite side of {scene_the} from {ref} to capture a reverse rear counter-shot{hli_tail}."
    elif el_clause_hli:
        det_hli = f"Change the camera angle of {scene_the} from {ref} to {el_clause_hli}{f' with {dist_clause_hli}' if dist_clause_hli else ''}."
    elif dist_clause_hli:
        det_hli = f"Change the camera framing of {scene_the} from {ref} to {dist_clause_hli}."
    else:
        det_hli = f"Change the camera viewpoint of {scene_the} from {ref}."

    if inf_desc and len(inf_desc) >= 40:
        hli = det_hli
        desc = inf_desc
    else:
        target_wall = right_wall if target_side == "right" else left_wall
        target_items = right_items if target_side == "right" else left_items
        cam_items = left_items if cam_side == "left" else right_items

        el_clause = ""
        if el >= 72.0:
            el_clause = f"a top-down {el_i}-degree bird's-eye overhead angle looking straight down"
        elif el >= 38.0:
            el_clause = f"a high-angle {el_i}-degree downward angle from above"
        elif el >= 10.0:
            el_clause = f"an elevated {el_i}-degree downward angle"
        elif el <= -35.0:
            el_clause = f"a low-angle {abs(el_i)}-degree worm's-eye angle looking up from low level"
        elif el <= -10.0:
            el_clause = f"a low-angle {abs(el_i)}-degree upward angle"

        dist_clause = ""
        if dist <= 0.65:
            dist_clause = "closer close-up framing"
        elif dist <= 0.86:
            dist_clause = "closer medium framing"
        elif dist >= 1.45:
            dist_clause = "wide pulled-back framing"
        elif dist >= 1.14:
            dist_clause = "slightly wider framing"

        extra_cam_bits = [x for x in (el_clause, dist_clause) if x]
        extra_cam_tail = f", with {', '.join(extra_cam_bits)}" if extra_cam_bits else ""

        if abs_az >= 3.0:
            if abs_az < 65.0:
                hli = f"Shift the camera viewpoint {az_i} degrees to the {target_side} to capture a three-quarter view of {scene_the} from {ref}{extra_cam_tail}."
                near_desc = cam_items or f"elements on the {cam_side}"
                mid_desc = center_items or f"central elements of {scene_the}"
                far_desc = target_wall or target_items or f"the {target_side} side of {scene_the}"
                desc = (
                    f"Rotate the camera {az_i} degrees to the {target_side} into a three-quarter view of {scene_the} from {ref}{extra_cam_tail}. "
                    f"The {near_desc} sit closer in the near-{cam_side} foreground, the {mid_desc} angle obliquely toward the {cam_side}, "
                    f"and {far_desc} turns obliquely toward the camera with {floor_the} extending across the foreground."
                )
            elif abs_az < 118.0:
                hli = f"Shift the camera viewpoint {az_i} degrees to the {target_side} to capture a perpendicular side-angle view of {scene_the} from {ref}{extra_cam_tail}."
                if is_outdoor:
                    facing_str = _join_unique_phrases([target_wall, target_items]) or f"the {target_side} side of {scene_the}"
                    if not facing_str.lower().startswith("the "):
                        facing_str = f"the {facing_str}"
                    desc = (
                        f"Turn the camera {az_i} degrees to the {target_side} in {ref} so it faces directly straight-on across at {facing_str}{extra_cam_tail}. "
                        f"{facing_str[0].upper() + facing_str[1:]} spans completely flat and parallel from the left edge to the right edge of the frame "
                        f"in a straight-on architectural elevation view, with {floor_the} running strictly horizontally left-to-right across the bottom foreground."
                    )
                elif target_wall:
                    receding_str = _join_unique_phrases([cam_items, center_items, back_wall]) or f"the original center-background of {scene_the}"
                    facing_str = target_wall
                    if target_items and target_items.lower() not in target_wall.lower():
                        facing_str = f"{target_wall} with {target_items}"
                    if not facing_str.lower().startswith("the "):
                        facing_str = f"the {facing_str}"
                    desc = (
                        f"Rotate the camera angle {az_i} degrees to the {target_side}, presenting a perpendicular side view of {scene_the} from {ref}{extra_cam_tail}. "
                        f"The {receding_str} appear in steep side profile receding along the {cam_side}, while {facing_str} faces directly forward across the frame "
                        f"with {floor_the} extending horizontally across the bottom foreground."
                    )
                else:
                    receding_str = _join_unique_phrases([target_items, center_items, back_wall]) or f"the original background wall and items of {scene_the}"
                    newly_revealed = (
                        f"the newly revealed {target_side} side of {scene_the}"
                        if is_outdoor
                        else f"the newly revealed plain {target_side} wall of {scene_the}"
                    )
                    desc = (
                        f"Rotate the camera angle {az_i} degrees to the {target_side}, presenting a perpendicular side view of {scene_the} from {ref}{extra_cam_tail}. "
                        f"The {receding_str} appear in steep side profile receding along the {cam_side}, while {newly_revealed} faces directly forward across the frame "
                        f"with {floor_the} extending horizontally across the bottom foreground."
                    )
            elif abs_az < 158.0:
                hli = f"Move the camera {az_i} degrees around behind the {cam_side} side of {scene_the} from {ref} to capture a rear three-quarter counter-shot{extra_cam_tail}."
                all_main = _join_unique_phrases([center_items, target_items]) or f"the main elements of {scene_the}"
                desc = (
                    f"Move the camera {az_i} degrees around behind the {cam_side} side of {scene_the} from {ref}, looking diagonally back toward where the original camera stood{extra_cam_tail}. "
                    f"The {all_main} are seen from behind at a rear three-quarter angle across {floor_the}, revealing the opposite side of {scene_the}."
                )
            else:
                hli = f"Move the camera 180 degrees to the opposite side of {scene_the} from {ref} to capture a reverse rear counter-shot{extra_cam_tail}."
                all_main = _join_unique_phrases([left_items, center_items, right_items]) or f"the subjects and furnishings of {scene_the}"
                desc = (
                    f"Move the camera 180 degrees to the opposite side of {scene_the} from {ref}, looking straight back toward where the original camera stood{extra_cam_tail}. "
                    f"The {all_main} are seen from behind with original left and right sides swapped, and the opposite side of {scene_the} appears across {floor_the}."
                )
        else:
            if el_clause:
                hli = f"Change the camera angle of {scene_the} from {ref} to {el_clause}{f' with {dist_clause}' if dist_clause else ''}."
            elif dist_clause:
                hli = f"Change the camera framing of {scene_the} from {ref} to {dist_clause}."
            else:
                hli = f"Change the camera viewpoint of {scene_the} from {ref}."
            desc = hli

        bg_extra = str(background_hint or "").strip().rstrip(".")
        if bg_extra:
            desc = f"{desc} Newly revealed environment: {bg_extra}."
        g_extra = str(global_edit_prompt or "").strip().rstrip(".")
        if g_extra:
            desc = f"{desc} {g_extra}."

    # Build content_that_stay_the_same:
    # - Outdoor: style_reference so 2D street layouts rotate freely
    # - Indoor:  use Step 2 filtered `VISIBLE_OBJECTS` (excluding behind-camera objects that would
    #            anchor the camera at 0 deg) so Ideogram 4.6 can actually complete the 90 deg turn
    if is_outdoor:
        all_objects = inf_vis or _join_unique_phrases([left_items, center_items, right_items])
        stay_desc = (
            f"The {all_objects}, {floor_desc}, and architectural materials and textures from {ref}."
            if all_objects
            else f"All buildings, architectural materials, textures, and {floor_desc} from {ref}."
        )
        content_stay = [{"type": "style_reference", "desc": stay_desc}]
    else:
        kept_objects = inf_vis
        if not kept_objects:
            if 65.0 <= abs_az < 118.0:
                # Fallback without Step 2: exclude cam_side objects (they are beside/behind the camera)
                target_items_fb = right_items if target_side == "right" else left_items
                kept_objects = _join_unique_phrases([target_items_fb, center_items])
            else:
                kept_objects = _join_unique_phrases([left_items, center_items, right_items])
        content_stay = []
        if kept_objects:
            kept_clean = re.sub(r"\s*\([^)]*wall[^)]*\)", "", kept_objects, flags=re.IGNORECASE).strip()
            kept_clean = re.sub(r"\b(?:left|right|back|plain|off-white)\s+wall\b,?\s*", "", kept_clean, flags=re.IGNORECASE).strip(" ,.")
            if kept_clean:
                content_stay.append({
                    "type": "object_reference:object_same",
                    "desc": f"The {kept_clean} from {ref}.",
                })
        content_stay.append({
            "type": "style_reference",
            "desc": f"The {floor_desc} and room wall materials and textures from {ref}.",
        })

    payload = {
        "instruction_caption": {
            "high_level_instruction": hli,
            "content_change_instructions": [
                {
                    "type": "perspective_shift",
                    "desc": desc,
                }
            ],
            "content_that_stay_the_same": content_stay,
            "style_change_instructions": [],
            "style_that_stay_the_same": [
                {
                    "type": "style_reference",
                    "desc": f"{style_the} from {ref}.",
                }
            ],
        }
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def build_direct_vl_camera_angle_prompt(
    backend_id: str,
    facts: dict,
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "<image1>",
    background_hint: str = "",
    global_edit_prompt: str = "",
    inferred_view: dict = None,
) -> str:
    """Build a model-adapted natural-language 3D camera-angle prompt from 2-step VL facts &
    3D viewpoint reasoning for non-Ideogram backends (Qwen-Image-2.1, FLUX 3 Image Klein,
    MiniMax-H3-Image). Uses photo-caption style for FLUX 3 and 3D re-photograph style for
    Qwen 2.1 / MiniMax-H3."""
    bk = str(backend_id or "").strip().lower()
    az = float(azimuth or 0.0)
    el = float(elevation or 0.0)
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    abs_az = abs(az)
    target_side = "right" if az >= 0 else "left"
    ref = str(primary_tag or ("image 1" if bk == "flux3_klein" else "<image1>")).strip()

    is_outdoor = (str(facts.get("scene_type") or "").lower() == "outdoor")
    scene_name = str(facts.get("scene") or ("street scene" if is_outdoor else "room")).strip()
    if scene_name.lower().startswith(("a ", "an ", "the ")):
        scene_the = re.sub(r"^(?:a|an|the)\s+", "the ", scene_name, flags=re.IGNORECASE)
    else:
        scene_the = f"the {scene_name}"

    left_items = str(facts.get("left_items") or "").strip()
    center_items = str(facts.get("center_items") or "").strip()
    right_items = str(facts.get("right_items") or "").strip()
    floor_desc = str(facts.get("floor") or ("paved street and sidewalk" if is_outdoor else "floor")).strip()
    style_desc = str(facts.get("style") or "realistic photographic style, natural lighting, and color palette").strip()

    raw_json = build_ideogram46_vl_direct_angle_json(
        facts=facts,
        azimuth=az,
        elevation=el,
        distance=dist,
        primary_tag=ref,
        background_hint=background_hint,
        global_edit_prompt=global_edit_prompt,
        inferred_view=inferred_view,
    )
    hli = ""
    desc = ""
    try:
        ic = json.loads(raw_json).get("instruction_caption") or {}
        hli = str(ic.get("high_level_instruction") or "").strip()
        cci = ic.get("content_change_instructions") or []
        if cci and isinstance(cci[0], dict):
            desc = str(cci[0].get("desc") or "").strip()
    except Exception:
        pass

    inf_vis = str((inferred_view or {}).get("visible_objects") or "").strip()
    target_items = right_items if target_side == "right" else left_items
    target_wall = str(facts.get("right_wall" if target_side == "right" else "left_wall") or "").strip()
    cam_side = "left" if az >= 0 else "right"
    if 65.0 <= abs_az < 118.0 and is_outdoor:
        kept_objects = _join_unique_phrases([target_wall, target_items]) or inf_vis
    elif 65.0 <= abs_az < 118.0 and not is_outdoor:
        kept_objects = _join_unique_phrases([target_items, inf_vis or center_items])
    else:
        kept_objects = inf_vis or _join_unique_phrases([left_items, center_items, right_items])
    kept_clean = re.sub(r"\s*\([^)]*wall[^)]*\)", "", kept_objects, flags=re.IGNORECASE).strip()
    kept_clean = re.sub(r"\b(?:left|right|back|plain|off-white)\s+wall\b,?\s*", "", kept_clean, flags=re.IGNORECASE).strip(" ,.")

    depth_anchor = ""
    if 65.0 <= abs_az < 118.0 and not is_outdoor and target_items and center_items:
        t_clean = re.sub(r"\s*\([^)]*wall[^)]*\)", "", target_items, flags=re.IGNORECASE).strip(" ,.")
        c_clean = re.sub(r"\s*\([^)]*wall[^)]*\)", "", center_items, flags=re.IGNORECASE).strip(" ,.")
        if t_clean and c_clean and "(along " not in target_items.lower():
            depth_anchor = (
                f" Place the {t_clean} strictly in the far-{cam_side} corner beyond the {c_clean} "
                f"(never on the near-{cam_side} foreground side of the {c_clean})."
            )

    preserve_parts = []
    if kept_clean:
        preserve_parts.append(f"the {kept_clean}")
    if floor_desc:
        preserve_parts.append(f"the {floor_desc}")
    if style_desc:
        preserve_parts.append(f"the {style_desc}")
    preserve_str = ", ".join(preserve_parts) if preserve_parts else "the exact subjects, materials, colors, and lighting"

    if bk == "flux3_klein":
        if is_outdoor and 65.0 <= abs_az < 118.0:
            facade_lbl = _join_unique_phrases([target_wall, target_items]) or f"the {target_side} side of {scene_the}"
            floor_the_f = floor_desc if floor_desc.lower().startswith("the ") else f"the {floor_desc}"
            az_i_f = int(round(abs_az))
            prompt = (
                f"Turn the camera {az_i_f} degrees to the {target_side} in {ref} so the viewer is facing directly straight-on across at the {facade_lbl}. "
                f"Show the {facade_lbl} completely flat and parallel from the left edge to the right edge of the frame in a straight-on architectural elevation view, "
                f"with {floor_the_f} and curb running strictly horizontally left-to-right across the bottom foreground. "
                f"Match the exact buildings, signs, materials, trees, and {style_desc} from {ref}, with no receding down-the-street road perspective."
            )
        else:
            body_bits = [f"Create a realistic photograph of {scene_the} from {ref} from a completely new 3D camera viewpoint."]
            if desc:
                body_bits.append(desc)
            elif hli:
                body_bits.append(hli)
            body_bits.append(f"Keep the exact materials, textures, and lighting of {preserve_str} from {ref}." + depth_anchor)
            prompt = " ".join(b.strip() for b in body_bits if b and b.strip())
    elif bk == "minimax_h3":
        if is_outdoor and 65.0 <= abs_az < 118.0:
            facade_lbl = _join_unique_phrases([target_wall, target_items]) or f"the {target_side} side of {scene_the}"
            floor_the_h3 = floor_desc if floor_desc.lower().startswith("the ") else f"the {floor_desc}"
            az_i_h3 = int(round(abs_az))
            prompt = (
                f"Re-photograph {scene_the} from {ref} with the camera rotated a full {az_i_h3} degrees to the {target_side}, "
                f"looking perpendicularly straight across at the {facade_lbl}. "
                f"The {facade_lbl} spans flat and parallel from the left edge to the right edge of the frame in a straight-on architectural elevation view, "
                f"with {floor_the_h3} and curb running strictly horizontally left-to-right across the bottom foreground "
                f"and the original straight-ahead road corridor out of frame. "
                f"Preserve the exact architectural materials, signage, trees, colors, and {style_desc} from {ref}."
            )
        else:
            anti_anchor_h3 = (
                f" Do not keep the original flat front-facing framing of {ref}."
                if (abs_az >= 20.0 or abs(el) >= 25.0)
                else ""
            )
            desc_clean = re.sub(r"\s*\([^)]*wall[^)]*\)", "", desc, flags=re.IGNORECASE).strip()
            hli_clean = re.sub(r"\s*\([^)]*wall[^)]*\)", "", hli, flags=re.IGNORECASE).strip()
            lead = f"Re-photograph the entire 3D scene of {scene_the} from {ref} from a completely new 3D camera position."
            tail = f"Maintain the exact same appearance, materials, colors, and lighting of {preserve_str} from {ref}."
            body_bits = [lead]
            if hli_clean:
                body_bits.append(hli_clean)
            if desc_clean and desc_clean != hli_clean:
                body_bits.append(desc_clean)
            body_bits.append(tail + depth_anchor + anti_anchor_h3)
            prompt = " ".join(b.strip() for b in body_bits if b and b.strip())
    else:
        anti_anchor = (
            f" Do not keep the original flat front-facing framing of {ref} and never horizontally mirror-flip {ref}."
            if (abs_az >= 20.0 or abs(el) >= 25.0)
            else ""
        )
        lead = f"Re-photograph the entire 3D scene of {scene_the} from {ref} from a completely new 3D camera position."
        tail = f"Maintain the exact same appearance, materials, colors, and lighting of {preserve_str} from {ref}."
        body_bits = [lead]
        if hli:
            body_bits.append(hli)
        if desc and desc != hli:
            body_bits.append(desc)
        body_bits.append(tail + depth_anchor + anti_anchor)
        prompt = " ".join(b.strip() for b in body_bits if b and b.strip())
    bg_extra = str(background_hint or "").strip().rstrip(".")
    if bg_extra and bg_extra.lower() not in prompt.lower():
        prompt = f"{prompt} Newly revealed background environment: {bg_extra}."
    g_extra = str(global_edit_prompt or "").strip().rstrip(".")
    if g_extra and g_extra.lower() not in prompt.lower():
        prompt = f"{prompt} {g_extra}."
    return prompt.strip()


def execute_backend_camera_angle_shot(
    backend,
    source_pil: Image.Image,
    target_w: int,
    target_h: int,
    ui_azimuth: float,
    ui_elevation: float,
    distance: float,
    negative_prompt: str,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    preview_mode: str = "auto",
    background_hint: str = "",
    global_edit_prompt: str = "",
    unique_id=None,
    shot_idx: int = 0,
    total_shots: int = 1,
    source_cache_key: str = "",
    **_unused_kwargs,
):
    """Execute one full-360° 3D Camera Angle shot across ALL backends (-180..+180° Azimuth, -60..+90° Elevation, 0.35..2.50x Distance):
    - Ideogram 4.6 dev: 2-Step VL Scene Extract + Text-Only 3D View Inference -> native `instruction_caption` JSON (MagicPrompt LoRA OFF).
    - Qwen-Image-2.1 / FLUX 3 Image Klein: 2-Step VL Scene Extract + Text-Only 3D View Inference -> model-adapted natural-language prompt.
    - MiniMax-H3-Image: Direct 360° camera prompt (`build_direct_camera_angle_prompt`, VL skipped for speed & object retention)."""
    caps = backend.capabilities
    bk = caps.backend_id
    az, el, dist = clamp_angle_for_backend(ui_azimuth, ui_elevation, distance, bk)
    shot_prefix = f"Shot {shot_idx + 1}/{total_shots} " if total_shots > 1 else ""
    primary_tag = backend.format_ref_tag(1)

    extra_neg = "gray border, white border, black border, seam, frame, letterbox, duplicated objects, collage, watermark"
    eff_neg = (
        (f"{negative_prompt}, {extra_neg}" if str(negative_prompt or "").strip() else extra_neg)
        if caps.supports_negative
        else ""
    )

    if bk == "ideogram_46":
        lbl = format_angle_shot_label(az, el, dist)
        emit_editor_status(
            unique_id,
            f"[{caps.display_name}] {shot_prefix}Angle ({lbl})",
            shot_idx,
            max(1, total_shots),
            "sampling",
        )
        src_rgb_orig = source_pil.convert("RGB")
        src_resized = src_rgb_orig.resize((target_w, target_h), Image.Resampling.LANCZOS)
        src_t = pil_to_tensor(src_resized)
        enc_res = max(target_w, target_h)

        # Step 1: Extract factual 5-zone scene inventory using clean Qwen3-VL (MagicPrompt LoRA OFF).
        # Step 2: Deterministically build Ideogram 4.6 instruction_caption JSON in Python so concrete
        # furniture/floor are preserved without LLM left/right rewrites or layout drift.
        cached_s1 = get_cached_vl_scene_facts(src_rgb_orig, source_cache_key=source_cache_key)
        s1_tag = " • Cached" if cached_s1 is not None else ""
        if cached_s1 is not None:
            vl_facts, vl_raw = cached_s1
        else:
            emit_editor_status(
                unique_id,
                f"[{caps.display_name}] {shot_prefix}VL Scene Extract ({lbl})",
                shot_idx,
                max(1, total_shots),
                "analyzing",
            )
            vl_facts, vl_raw = extract_ideogram46_scene_facts_vl(
                clip=getattr(backend, "clip", None),
                source_pil=src_rgb_orig,
                image_tensor=None,
                seed=int(seed),
                source_cache_key=source_cache_key,
            )
        if vl_facts is not None:
            cached_s2 = get_cached_vl_rotated_view(
                source_pil=src_rgb_orig,
                azimuth=az,
                elevation=el,
                distance=dist,
                primary_tag=primary_tag,
                background_hint=background_hint,
                global_edit_prompt=global_edit_prompt,
                source_cache_key=source_cache_key,
            )
            s2_tag = " • Cached" if cached_s2 is not None else ""
            if cached_s2 is not None:
                inferred_view, vl_infer_raw = cached_s2
            else:
                emit_editor_status(
                    unique_id,
                    f"[{caps.display_name}] {shot_prefix}VL 3D View Inference ({lbl})",
                    shot_idx,
                    max(1, total_shots),
                    "analyzing",
                )
                inferred_view, vl_infer_raw = infer_ideogram46_rotated_view_vl(
                    clip=getattr(backend, "clip", None),
                    source_pil=src_rgb_orig,
                    facts=vl_facts,
                    vl_raw_facts=vl_raw,
                    azimuth=az,
                    elevation=el,
                    distance=dist,
                    primary_tag=primary_tag,
                    background_hint=background_hint,
                    global_edit_prompt=global_edit_prompt,
                    seed=int(seed),
                    source_cache_key=source_cache_key,
                )
            prompt = build_ideogram46_vl_direct_angle_json(
                facts=vl_facts,
                azimuth=az,
                elevation=el,
                distance=dist,
                primary_tag=primary_tag,
                background_hint=background_hint,
                global_edit_prompt=global_edit_prompt,
                inferred_view=inferred_view,
            )
            if inferred_view is not None:
                logged_body = (
                    f"[VL Step 1: Scene Extract (Clean Qwen3-VL • MagicPrompt OFF{s1_tag})]\n{vl_raw}\n\n"
                    f"[VL Step 2: 3D Viewpoint Inference (Text-Only Qwen3-VL{s2_tag})]\n{vl_infer_raw}\n\n"
                    f"[Direct Instruction-Caption JSON]\n{prompt}"
                )
            else:
                logged_body = (
                    f"[VL Scene Extract (Clean Qwen3-VL • MagicPrompt OFF{s1_tag})]\n{vl_raw}\n\n"
                    f"[Direct Instruction-Caption JSON]\n{prompt}"
                )
        else:
            short_prompt = build_ideogram46_short_angle_prompt(
                azimuth=az,
                elevation=el,
                distance=dist,
                primary_tag=primary_tag,
                background_hint=background_hint,
                global_edit_prompt=global_edit_prompt,
            )
            prompt = build_ideogram46_fallback_angle_json(
                azimuth=az,
                elevation=el,
                distance=dist,
                primary_tag=primary_tag,
                background_hint=background_hint,
                global_edit_prompt=global_edit_prompt,
            )
            logged_body = f"{short_prompt}\n\n[Fallback Direct Instruction-Caption JSON]\n{prompt}"

        emit_editor_status(
            unique_id,
            f"[{caps.display_name}] {shot_prefix}Angle ({lbl})",
            shot_idx,
            max(1, total_shots),
            "sampling",
        )

        pos, neg, lat = backend.encode(
            prompt=prompt,
            negative_prompt=eff_neg,
            target_w=target_w,
            target_h=target_h,
            enc_resolution=enc_res,
            image_list=[src_t],
        )
        dec_t, out_pil, out_w, out_h = backend.sample_and_decode(
            positive=pos,
            negative=neg,
            latent=lat,
            target_w=target_w,
            target_h=target_h,
            enc_resolution=enc_res,
            seed=int(seed),
            steps=int(steps),
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            denoise=1.0,
            force_zero_latent=True,
            preview_mode=preview_mode,
            allow_snapback=False,
        )
        if (out_w, out_h) != (target_w, target_h):
            out_pil = out_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
            dec_t = pil_to_tensor(out_pil)
        return dec_t, out_pil, f"[{caps.display_name} Angle • {lbl}]\n{logged_body}"

    # -----------------------------------------------------------------
    # All Other Backends (Qwen-Image-2.1 / FLUX 3 Image Klein / MiniMax-H3-Image):
    # - Qwen 2.1 & FLUX 3: Full 360° with shared 2-Step VL Scene Extract + Text-Only 3D View Inference.
    # - MiniMax-H3: Full 360° Direct Camera Angle (VL skipped so native 3D reasoning preserves all objects).
    # -----------------------------------------------------------------
    lbl = format_angle_shot_label(az, el, dist)
    src_rgb_orig = source_pil.convert("RGB")
    src_resized = src_rgb_orig.resize((target_w, target_h), Image.Resampling.LANCZOS)
    src_t = pil_to_tensor(src_resized)
    enc_res = max(target_w, target_h)

    vl_facts = None
    vl_raw = ""
    inferred_view = None
    vl_infer_raw = ""
    s1_tag = ""
    s2_tag = ""
    backend_clip = getattr(backend, "vl_clip", None) or getattr(backend, "clip", None)
    cached_s1 = get_cached_vl_scene_facts(src_rgb_orig, source_cache_key=source_cache_key)
    if cached_s1 is not None:
        vl_facts, vl_raw = cached_s1
        s1_tag = " • Cached"
    elif backend_clip is not None:
        emit_editor_status(
            unique_id,
            f"[{caps.display_name}] {shot_prefix}VL Scene Extract ({lbl})",
            shot_idx,
            max(1, total_shots),
            "analyzing",
        )
        try:
            vl_facts, vl_raw = extract_ideogram46_scene_facts_vl(
                clip=backend_clip,
                source_pil=src_rgb_orig,
                image_tensor=None,
                seed=int(seed),
                source_cache_key=source_cache_key,
            )
        except Exception as e_vl1:
            print(f"[ComfyUI-jvXimage-editor] [{caps.display_name}] VL Step 1 fallback: {e_vl1}")
            vl_facts, vl_raw = None, ""

    if vl_facts is not None:
        cached_s2 = get_cached_vl_rotated_view(
            source_pil=src_rgb_orig,
            azimuth=az,
            elevation=el,
            distance=dist,
            primary_tag=primary_tag,
            background_hint=background_hint,
            global_edit_prompt=global_edit_prompt,
            source_cache_key=source_cache_key,
        )
        if cached_s2 is not None:
            inferred_view, vl_infer_raw = cached_s2
            s2_tag = " • Cached"
        elif backend_clip is not None:
            emit_editor_status(
                unique_id,
                f"[{caps.display_name}] {shot_prefix}VL 3D View Inference ({lbl})",
                shot_idx,
                max(1, total_shots),
                "analyzing",
            )
            try:
                inferred_view, vl_infer_raw = infer_ideogram46_rotated_view_vl(
                    clip=backend_clip,
                    source_pil=src_rgb_orig,
                    facts=vl_facts,
                    vl_raw_facts=vl_raw,
                    azimuth=az,
                    elevation=el,
                    distance=dist,
                    primary_tag=primary_tag,
                    background_hint=background_hint,
                    global_edit_prompt=global_edit_prompt,
                    seed=int(seed),
                    source_cache_key=source_cache_key,
                )
            except Exception as e_vl2:
                print(f"[ComfyUI-jvXimage-editor] [{caps.display_name}] VL Step 2 fallback: {e_vl2}")
                inferred_view, vl_infer_raw = None, ""

        prompt = build_direct_vl_camera_angle_prompt(
            backend_id=bk,
            facts=vl_facts,
            azimuth=az,
            elevation=el,
            distance=dist,
            primary_tag=primary_tag,
            background_hint=background_hint,
            global_edit_prompt=global_edit_prompt,
            inferred_view=inferred_view,
        )
        if inferred_view is not None:
            logged_body = (
                f"[VL Step 1: Scene Extract{s1_tag}]\n{vl_raw}\n\n"
                f"[VL Step 2: 3D Viewpoint Inference (Text-Only){s2_tag}]\n{vl_infer_raw}\n\n"
                f"[Direct Angle Prompt]\n{prompt}"
            )
        else:
            logged_body = (
                f"[VL Scene Extract{s1_tag}]\n{vl_raw}\n\n"
                f"[Direct Angle Prompt]\n{prompt}"
            )
    else:
        prompt = build_direct_camera_angle_prompt(
            azimuth=az,
            elevation=el,
            distance=dist,
            primary_tag=primary_tag,
            background_hint=background_hint,
            global_edit_prompt=global_edit_prompt,
        )
        logged_body = prompt

    emit_editor_status(
        unique_id,
        f"[{caps.display_name}] {shot_prefix}Angle ({lbl})",
        shot_idx,
        max(1, total_shots),
        "sampling",
    )
    pos, neg, lat = backend.encode(
        prompt=prompt,
        negative_prompt=eff_neg,
        target_w=target_w,
        target_h=target_h,
        enc_resolution=enc_res,
        image_list=[src_t],
    )
    dec_t, out_pil, out_w, out_h = backend.sample_and_decode(
        positive=pos,
        negative=neg,
        latent=lat,
        target_w=target_w,
        target_h=target_h,
        enc_resolution=enc_res,
        seed=int(seed),
        steps=int(steps),
        cfg=float(cfg),
        sampler_name=sampler_name,
        scheduler=scheduler,
        denoise=1.0,
        force_zero_latent=True,
        preview_mode=preview_mode,
    )
    if (out_w, out_h) != (target_w, target_h):
        out_pil = out_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
        dec_t = pil_to_tensor(out_pil)
    return dec_t, out_pil, f"[{caps.display_name} Angle • {lbl}]\n{logged_body}"
