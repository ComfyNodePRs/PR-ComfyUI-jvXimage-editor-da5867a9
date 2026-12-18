import inspect
import json

import cv2
import numpy as np
from PIL import Image

from .layout import (
    _compute_shift_invariant_fg_diff,
    _estimate_crop_ecc_matrix,
    _fill_binary_holes_u8,
    describe_crop_ambient_lighting,
    is_airborne_prompt,
)
from .utils import (
    contains_non_ascii,
    emit_editor_status,
    pil_to_tensor,
    translate_to_english,
)


def _joint_edge_guided_smooth(
    delta_rgb: np.ndarray,
    guide_rgb: np.ndarray,
    sigma_space: float = 14.0,
    sigma_color: float = 26.0,
) -> np.ndarray:
    """Fast edge-preserving joint guided smoothing of a 3-channel lighting delta field `delta_rgb`
    using `guide_rgb` edges so AI relighting gradients transfer smoothly across 3D surfaces
    without bleeding across sharp internal edges (e.g. white collar vs navy blazer, dark eyes vs yellow body)."""
    h, w = guide_rgb.shape[:2]
    if h < 8 or w < 8:
        return delta_rgb

    # Downsample to ~1/2 resolution for fast multi-tap edge-aware bilateral weighting, then joint-upsample
    ds = 2 if min(h, w) >= 128 else 1
    sh, sw = max(4, h // ds), max(4, w // ds)
    g_small = cv2.resize(guide_rgb, (sw, sh), interpolation=cv2.INTER_AREA) if ds > 1 else guide_rgb
    d_small = cv2.resize(delta_rgb, (sw, sh), interpolation=cv2.INTER_AREA) if ds > 1 else delta_rgb

    rad = max(2, min(6, int(round(sigma_space / float(ds * 2.5)))))
    pad = rad * 2
    g_pad = np.pad(g_small, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    d_pad = np.pad(d_small, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

    acc = np.zeros_like(d_small, dtype=np.float32)
    w_sum = np.zeros((sh, sw, 1), dtype=np.float32)
    inv_2sc2 = 1.0 / max(1.0, 2.0 * (sigma_color ** 2))
    inv_2ss2 = 1.0 / max(1.0, 2.0 * ((sigma_space / float(ds)) ** 2))

    # Sparse 2-ring neighborhood stencil (17 taps) gives smooth edge-stopped relighting in <6ms
    taps = [(0, 0)]
    for r_mul in (1, 2):
        st = max(1, (rad * r_mul) // 2)
        taps.extend([
            (-st, 0), (st, 0), (0, -st), (0, st),
            (-st, -st), (-st, st), (st, -st), (st, st),
        ])
    seen_taps = []
    for t in taps:
        if t not in seen_taps:
            seen_taps.append(t)

    for dy, dx in seen_taps:
        g_nb = g_pad[pad + dy : pad + dy + sh, pad + dx : pad + dx + sw]
        d_nb = d_pad[pad + dy : pad + dy + sh, pad + dx : pad + dx + sw]
        c_dist2 = np.mean((g_nb - g_small) ** 2, axis=2, keepdims=True)
        s_dist2 = float(dy * dy + dx * dx)
        wt = np.exp(-c_dist2 * inv_2sc2 - s_dist2 * inv_2ss2).astype(np.float32)
        acc += d_nb * wt
        w_sum += wt

    smooth_small = acc / np.maximum(w_sum, 1e-5)
    if ds == 1:
        return smooth_small

    # Joint bilateral upsample (4 bilinear-shifted candidates weighted by guide color affinity)
    up_base = cv2.resize(smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)
    g_up = cv2.resize(g_small, (w, h), interpolation=cv2.INTER_LINEAR)
    guide_err = np.mean(np.abs(guide_rgb - g_up), axis=2, keepdims=True)
    # Where guide has a sharp edge, softly attenuate cross-edge interpolation halo
    edge_guard = np.exp(-((guide_err / max(8.0, sigma_color * 0.85)) ** 2)).astype(np.float32)
    return up_base * edge_guard + cv2.GaussianBlur(delta_rgb, (3, 3), 0) * (1.0 - edge_guard) * 0.15


def _build_placed_subject_and_apron_masks(
    after_rgb: np.ndarray,
    orig_rgb: np.ndarray,
    qualifying_bboxes: list,
):
    """Detect actual placed/edited subject pixels (`subj_mask`), silhouette rim (`rim_mask`),
    per-component masks (`comp_list`), and downward/lateral ground-shadow apron (`apron_mask`)."""
    h, w = after_rgb.shape[:2]
    fg_diff = _compute_shift_invariant_fg_diff(after_rgb, orig_rgb, radius=2)

    subj_union_u8 = np.zeros((h, w), dtype=np.uint8)
    apron_union = np.zeros((h, w), dtype=np.float32)
    comp_records = []

    for bb in qualifying_bboxes:
        bx1 = max(0, min(w - 2, int(round(float(bb.get("x", 0.0)) * w))))
        by1 = max(0, min(h - 2, int(round(float(bb.get("y", 0.0)) * h))))
        bx2 = max(bx1 + 2, min(w, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * w))))
        by2 = max(by1 + 2, min(h, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * h))))
        bw = max(4, bx2 - bx1)
        bh = max(4, by2 - by1)

        pad_x = max(8, int(round(bw * 0.18)))
        pad_top = max(6, int(round(bh * 0.12)))
        pad_bot = max(10, int(round(bh * 0.24)))
        sx1, sy1 = max(0, bx1 - pad_x), max(0, by1 - pad_top)
        sx2, sy2 = min(w, bx2 + pad_x), min(h, by2 + pad_bot)

        sub_diff = fg_diff[sy1:sy2, sx1:sx2]
        cand_u8 = (sub_diff > 13.5).astype(np.uint8) * 255
        k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, k_cl)

        core_local = np.zeros_like(cand_u8, dtype=bool)
        core_local[max(0, by1 - sy1) : min(sy2 - sy1, by2 - sy1), max(0, bx1 - sx1) : min(sx2 - sx1, bx2 - sx1)] = True

        num_c, lbl_c = cv2.connectedComponents((cand_u8 > 0).astype(np.uint8), connectivity=8)
        comp_local = np.zeros_like(cand_u8)
        for cid in range(1, num_c):
            cm = (lbl_c == cid)
            if np.any(cm & core_local):
                comp_local[cm] = 255

        comp_local = _fill_binary_holes_u8(comp_local)
        if int((comp_local > 0).sum()) < max(32, int(bw * bh * 0.04)):
            # Fallback if edit was very subtle in color
            fallback_m = ((sub_diff > 5.5) & core_local).astype(np.uint8) * 255
            comp_local = _fill_binary_holes_u8(cv2.morphologyEx(fallback_m, cv2.MORPH_CLOSE, k_cl))

        if int((comp_local > 0).sum()) < 16:
            continue

        full_comp_u8 = np.zeros((h, w), dtype=np.uint8)
        full_comp_u8[sy1:sy2, sx1:sx2] = comp_local
        subj_union_u8 = np.maximum(subj_union_u8, full_comp_u8)

        ys_p, xs_p = np.where(full_comp_u8 > 0)
        act_x1, act_x2 = int(xs_p.min()), int(xs_p.max()) + 1
        act_y1, act_y2 = int(ys_p.min()), int(ys_p.max()) + 1
        act_w = max(8, act_x2 - act_x1)
        act_h = max(8, act_y2 - act_y1)
        is_air_bb = is_airborne_prompt(str(bb.get("prompt") or ""))
        comp_records.append((full_comp_u8, act_x1, act_y1, act_x2, act_y2, is_air_bb))

        if is_air_bb:
            continue

        # Build elliptical ground-shadow & surface-reflection apron anchored around the actual base `act_y2`
        rx_a = max(16.0, act_w * 0.92)
        ry_up = max(10.0, act_h * 0.24)
        ry_dn = max(18.0, min(float(h) * 0.24, act_h * 0.38))
        ax1 = max(0, int(round((act_x1 + act_x2) * 0.5 - rx_a)))
        ax2 = min(w, int(round((act_x1 + act_x2) * 0.5 + rx_a)))
        ay1 = max(0, int(round(act_y2 - ry_up)))
        ay2 = min(h, int(round(act_y2 + ry_dn)))
        if ay2 > ay1 and ax2 > ax1:
            yy, xx = np.mgrid[ay1:ay2, ax1:ax2].astype(np.float32)
            cx_a = (act_x1 + act_x2) * 0.5
            cy_a = float(act_y2)
            ry_eff = np.where(yy >= cy_a, ry_dn, ry_up)
            norm_d = np.sqrt(((xx - cx_a) / rx_a) ** 2 + ((yy - cy_a) / np.maximum(ry_eff, 1.0)) ** 2)
            ell = np.clip(1.0 - norm_d, 0.0, 1.0)
            ell = 0.5 - 0.5 * np.cos(np.pi * ell)
            apron_union[ay1:ay2, ax1:ax2] = np.maximum(apron_union[ay1:ay2, ax1:ax2], ell)

    if int((subj_union_u8 > 0).sum()) < 16:
        return None, None, None, []

    subj_f = (subj_union_u8 > 0).astype(np.float32)
    subj_mask = np.clip(cv2.GaussianBlur(subj_f, (5, 5), 1.2, borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)

    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    rim_raw = np.clip(
        cv2.dilate(subj_f, k_out, iterations=1) - cv2.erode(subj_f, k_in, iterations=1),
        0.0,
        1.0,
    )
    rim_mask = np.clip(cv2.GaussianBlur(rim_raw, (9, 9), 2.2, borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)
    apron_mask = np.clip(apron_union * (1.0 - subj_mask * 0.92), 0.0, 1.0)
    return subj_mask, rim_mask, apron_mask, comp_records


def _apply_analytical_optical_harmonize(
    after_rgb: np.ndarray,
    orig_rgb: np.ndarray,
    subj_mask: np.ndarray,
    rim_mask: np.ndarray,
    comp_records: list,
    tone_str: float = 0.24,
    wrap_str: float = 0.24,
    ao_str: float = 0.14,
) -> np.ndarray:
    """Fast (~15ms) physical optical integration:
    1) Per-object local black-level & ambient color-cast matching against surrounding background ring
       (eliminates milky studio black-point lift & cold/warm white-balance mismatch).
    2) Optical background light-wrap around subject silhouette rims (eliminates sharp sticker cutout edges).
    3) Subtle grounded contact-shadow ambient occlusion right beneath ground-resting subject bases."""
    h, w = after_rgb.shape[:2]
    work = after_rgb.copy()
    all_subj_bool = (subj_mask > 0.25)

    # 1) Per-object local black-point & ambient color-temperature harmonization
    k_r1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_r2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    for (comp_u8, x1, y1, x2, y2, _is_air) in comp_records:
        cm_bool = (comp_u8 > 0)
        if int(cm_bool.sum()) < 48:
            continue
        pad = 32
        ry1, ry2 = max(0, y1 - pad), min(h, y2 + pad)
        rx1, rx2 = max(0, x1 - pad), min(w, x2 + pad)
        c_sub = (comp_u8[ry1:ry2, rx1:rx2] > 0).astype(np.uint8)
        all_sub = all_subj_bool[ry1:ry2, rx1:rx2]
        ring = (cv2.dilate(c_sub, k_r2) > 0) & (cv2.dilate(c_sub, k_r1) == 0) & (~all_sub)
        if int(ring.sum()) < 48:
            continue

        bg_px = after_rgb[ry1:ry2, rx1:rx2][ring]
        fg_px = work[ry1:ry2, rx1:rx2][c_sub > 0]
        bg_lum = bg_px[:, 0] * 0.2126 + bg_px[:, 1] * 0.7152 + bg_px[:, 2] * 0.0722
        fg_lum = fg_px[:, 0] * 0.2126 + fg_px[:, 1] * 0.7152 + fg_px[:, 2] * 0.0722

        # Compare 12th-percentile darks (black-level / atmospheric haze floor) & midtone color cast
        bg_p12 = np.percentile(bg_px, 12, axis=0)
        fg_p12 = np.percentile(fg_px, 12, axis=0)
        black_shift = np.clip((bg_p12 - fg_p12) * tone_str * 0.65, -14.0, 14.0)

        # Ambient color-temperature cast (chromaticity offset normalized by luminance)
        bg_med = np.median(bg_px, axis=0)
        bg_med_l = max(20.0, float(np.median(bg_lum)))
        bg_cast = bg_med - np.mean(bg_med)
        cast_shift = np.clip(bg_cast * (tone_str * 0.45), -11.0, 11.0)

        c_soft = cv2.GaussianBlur(c_sub.astype(np.float32), (7, 7), 1.6, borderType=cv2.BORDER_REPLICATE)[:, :, None]
        patch = work[ry1:ry2, rx1:rx2]
        p_lum = (patch[:, :, 0] * 0.2126 + patch[:, :, 1] * 0.7152 + patch[:, :, 2] * 0.0722)[:, :, None]
        # Black-level shift applies mostly to darker/shadow tones; ambient cast applies across midtones
        dark_w = np.clip(1.0 - (p_lum / 185.0), 0.15, 1.0)
        mid_w = np.clip(p_lum / 140.0, 0.25, 1.0)
        delta_patch = black_shift.reshape(1, 1, 3) * dark_w + cast_shift.reshape(1, 1, 3) * mid_w
        work[ry1:ry2, rx1:rx2] = np.clip(patch + delta_patch * c_soft, 0.0, 255.0)

    # 2) Optical Background Light-Wrap onto silhouette rim
    if wrap_str > 0.01:
        # Fill subject region in orig_rgb with blurred surrounding background so subject doesn't wrap onto itself
        sig_bg = max(6.0, min(22.0, float(min(h, w)) * 0.016))
        bg_only_w = (1.0 - (subj_mask > 0.35).astype(np.float32))
        den = cv2.GaussianBlur(bg_only_w, (0, 0), sig_bg, borderType=cv2.BORDER_REPLICATE)[:, :, None] + 1e-4
        bg_bleed = np.zeros_like(after_rgb)
        for ch_i in range(3):
            bg_bleed[:, :, ch_i] = cv2.GaussianBlur(
                after_rgb[:, :, ch_i] * bg_only_w, (0, 0), sig_bg, borderType=cv2.BORDER_REPLICATE
            ) / den[:, :, 0]
        bg_lum_wrap = (bg_bleed[:, :, 0] * 0.2126 + bg_bleed[:, :, 1] * 0.7152 + bg_bleed[:, :, 2] * 0.0722) / 255.0
        # Stronger optical light-wrap against bright sky / sunlit background, gentle against dark backgrounds
        eff_wrap = (rim_mask * subj_mask * wrap_str * (0.45 + 0.75 * bg_lum_wrap))[:, :, None]
        eff_wrap = np.clip(eff_wrap, 0.0, 0.42)
        work = np.clip(work * (1.0 - eff_wrap) + bg_bleed * eff_wrap, 0.0, 255.0)

    # 3) Subtle Grounded Contact Ambient Occlusion (AO) directly under ground-touching subject bases
    if ao_str > 0.01:
        for (comp_u8, x1, y1, x2, y2, is_air_bb) in comp_records:
            if is_air_bb:
                continue
            ch_box = max(8, y2 - y1)
            cw_box = max(8, x2 - x1)
            if y2 >= h - 2:
                continue
            # Check surface immediately below `y2` (skip if open blue/bright sky!)
            probe_y1 = min(h - 1, y2 + 1)
            probe_y2 = min(h, y2 + max(4, min(18, ch_box // 10)))
            probe_px = after_rgb[probe_y1:probe_y2, max(0, x1) : min(w, x2)]
            if probe_px.size == 0:
                continue
            pr_m = np.median(probe_px.reshape(-1, 3), axis=0)
            pr_lum = float(pr_m[0] * 0.2126 + pr_m[1] * 0.7152 + pr_m[2] * 0.0722)
            is_open_sky = (pr_m[2] > pr_m[0] + 20.0) and (pr_m[2] > pr_m[1] + 8.0) and (pr_lum > 145.0)
            if is_open_sky:
                continue

            # Build contact strip from the lowest pixels of `comp_u8` in each column
            contact = np.zeros((h, w), dtype=np.float32)
            sub_m = comp_u8[max(0, y2 - max(8, int(ch_box * 0.14))) : y2, x1:x2] > 0
            y_off = max(0, y2 - max(8, int(ch_box * 0.14)))
            for col_i in range(sub_m.shape[1]):
                ys_col = np.where(sub_m[:, col_i])[0]
                if len(ys_col):
                    yb = min(h - 1, y_off + int(ys_col.max()) + 1)
                    contact[yb : min(h, yb + 3), x1 + col_i] = 1.0
            if float(contact.max()) < 0.5:
                continue
            ao_tight = cv2.GaussianBlur(contact, (0, 0), max(2.0, min(6.0, cw_box * 0.03)))
            ao_wide = cv2.GaussianBlur(contact, (0, 0), max(6.0, min(18.0, cw_box * 0.09)))
            ao_field = np.clip((ao_tight * 2.4 + ao_wide * 1.35) * (1.0 - subj_mask * 0.85), 0.0, 1.0)
            darken = 1.0 - np.clip(ao_field * ao_str, 0.0, 0.24)[:, :, None]
            work = np.clip(work * darken, 0.0, 255.0)

    return work


def _build_harmonize_prompt(backend_id: str, primary_tag: str, amb_cue: str, global_text: str) -> str:
    bk = str(backend_id or "").strip().lower()
    env_bits = [b.strip().rstrip(".") for b in (global_text, amb_cue) if b and b.strip()]
    env_note = f" ({'; '.join(env_bits)})" if env_bits else ""

    if bk == "ideogram_46":
        hli = (
            f"Harmonize the natural lighting, color temperature, edge light-wrap, atmospheric depth, "
            f"and grounded cast shadows across {primary_tag}{env_note} while keeping every subject and background detail intact."
        )
        desc = (
            f"Unify the illumination, existing ambient light direction and shading, ambient color balance, optical edge blending, "
            f"and atmospheric contrast across {primary_tag}{env_note}. Cast realistic grounded contact shadows and directional "
            f"ground shadows beneath the subjects onto the surface below, while strictly preserving every subject's exact "
            f"position, scale, pose, face, outfit, shape, and all surrounding background architecture and signage from {primary_tag}."
        )
        payload = {
            "instruction_caption": {
                "high_level_instruction": hli,
                "content_change_instructions": [
                    {"type": "lighting_change", "desc": desc}
                ],
                "content_that_stay_the_same": [
                    {
                        "type": "object_reference:object_same",
                        "desc": f"Every person, character, object, pose, face, and background structure in {primary_tag}.",
                    }
                ],
                "style_change_instructions": [],
                "style_that_stay_the_same": [
                    {
                        "type": "style_reference",
                        "desc": f"The realistic photographic style, camera angle, and sharp textures from {primary_tag}.",
                    }
                ],
            }
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    return (
        f"Photorealistically harmonize and unify the scene lighting, color temperature, ambient bounce light, "
        f"optical edge light-wrap, atmospheric depth, and grounded cast shadows across {primary_tag}{env_note} "
        f"so every subject blends seamlessly into the base environment under one consistent light source. "
        f"Render realistic contact shadows and directional cast shadows on the ground or surface beneath the subjects, "
        f"match the existing highlights and shaded sides to the scene's light direction, and strictly preserve every subject's "
        f"exact position, scale, pose, facial identity, fine details, and the surrounding background architecture and signage of {primary_tag}."
    )


def run_bbox_harmonize_pass(
    after_pil: Image.Image,
    orig_composite_pil: Image.Image,
    backend,
    bboxes: list,
    harmonize_mode: str,
    negative_prompt: str,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    preview_mode: str = "auto",
    global_prompt_text: str = "",
    unique_id=None,
    is_draft: bool = False,
):
    """Post-placement BBox Scene Harmonization Engine:
    - Modes: 'auto' (default), 'subtle', 'strong', 'off'.
    - Runs ONLY when visible non-remove, non-tryon BBoxes were placed/edited onto a base background.
    - Combines analytical optical light-wrap + local black-point/cast matching + contact AO (Draft & Full)
      with a full-scene AI Harmonize Pass + edge-guided relighting & shadow-apron transfer (Full Run),
      while keeping unedited background signage/details 100% bit-exact outside the subject + shadow apron."""
    if after_pil is None or orig_composite_pil is None or backend is None:
        return after_pil, ""

    mode = str(harmonize_mode or "auto").lower().strip()
    if mode not in ("auto", "subtle", "strong", "off") or mode == "off":
        return after_pil, ""

    qualifying = [
        bb
        for bb in (bboxes or [])
        if isinstance(bb, dict)
        and bb.get("visible", True)
        and str(bb.get("action") or "edit").strip().lower() not in ("remove", "delete", "del")
        and (not bool(bb.get("_tryon", False)))
        and (bool(str(bb.get("prompt") or "").strip()) or bool(str(bb.get("refPath") or "").strip()))
    ]
    if not qualifying:
        return after_pil, ""

    out_w, out_h = after_pil.size
    orig_resized = (
        orig_composite_pil.convert("RGB")
        if orig_composite_pil.size == (out_w, out_h)
        else orig_composite_pil.convert("RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)
    )
    after_rgb = np.asarray(after_pil.convert("RGB"), dtype=np.float32)
    orig_rgb = np.asarray(orig_resized, dtype=np.float32)

    # Safety guard: verify `orig_rgb` actually matches the unedited background outside the BBoxes.
    # (If a single-pass Global+BBox edit transformed the entire scene at once, subjects are already
    # generated under unified lighting and `orig_rgb` cannot be used for foreground diffing.)
    outside_bg_mask = np.ones((out_h, out_w), dtype=bool)
    for bb in qualifying:
        bx1 = max(0, min(out_w, int(round(float(bb.get("x", 0.0)) * out_w)) - 12))
        by1 = max(0, min(out_h, int(round(float(bb.get("y", 0.0)) * out_h)) - 12))
        bx2 = max(bx1, min(out_w, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * out_w)) + 12))
        by2 = max(by1, min(out_h, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * out_h)) + 12))
        outside_bg_mask[by1:by2, bx1:bx2] = False
    if int(outside_bg_mask.sum()) >= 256:
        out_bg_med = float(np.median(np.mean(np.abs(after_rgb[outside_bg_mask] - orig_rgb[outside_bg_mask]), axis=1)))
        if out_bg_med > 16.0:
            print(
                f"[ComfyUI-jvXimage-editor] Final Harmonize skipped: global scene already unified "
                f"(outside-BBox diff={out_bg_med:.1f})."
            )
            return after_pil, ""

    subj_mask, rim_mask, apron_mask, comp_records = _build_placed_subject_and_apron_masks(
        after_rgb=after_rgb,
        orig_rgb=orig_rgb,
        qualifying_bboxes=qualifying,
    )
    if subj_mask is None or not comp_records:
        return after_pil, ""

    if mode == "subtle":
        tone_str, wrap_str, ao_str = 0.16, 0.18, 0.10
        relight_str, shadow_str, max_d = 0.48, 0.68, 28.0
    elif mode == "strong":
        tone_str, wrap_str, ao_str = 0.30, 0.30, 0.18
        relight_str, shadow_str, max_d = 0.82, 0.94, 54.0
    else:
        tone_str, wrap_str, ao_str = 0.24, 0.24, 0.14
        relight_str, shadow_str, max_d = 0.66, 0.84, 38.0

    # Stage A: Fast analytical optical integration (runs in ~15ms on both Draft & Full)
    opt_rgb = _apply_analytical_optical_harmonize(
        after_rgb=after_rgb,
        orig_rgb=orig_rgb,
        subj_mask=subj_mask,
        rim_mask=rim_mask,
        comp_records=comp_records,
        tone_str=tone_str,
        wrap_str=wrap_str,
        ao_str=ao_str,
    )
    opt_pil = Image.fromarray(np.clip(opt_rgb, 0.0, 255.0).astype(np.uint8), mode="RGB")

    if is_draft:
        log = f"[Final Harmonize ({mode} • draft-optical) • integrated {len(comp_records)} placed region(s)]"
        return opt_pil, log

    # Stage B: Full-frame AI Scene Harmonize Pass + Edge-Guided Relighting & Ground Shadow Transfer
    caps = backend.capabilities
    emit_editor_status(
        unique_id,
        f"[{caps.display_name}] Final Harmonize ({len(comp_records)} obj)",
        0,
        1,
        "sampling",
    )
    step_ratio = 0.65 if mode == "strong" else 0.50
    h_steps = max(3, min(10, int(round(float(steps) * step_ratio))))
    amb_cue = describe_crop_ambient_lighting(np.clip(after_rgb, 0.0, 255.0).astype(np.uint8))
    g_clean = str(global_prompt_text or "").strip()
    if g_clean and contains_non_ascii(g_clean):
        g_clean = translate_to_english(g_clean)

    h_prompt = _build_harmonize_prompt(
        backend_id=caps.backend_id,
        primary_tag=backend.format_ref_tag(1),
        amb_cue=amb_cue,
        global_text=g_clean,
    )
    enc_res = max(out_w, out_h)

    try:
        h_pos, h_neg, h_lat = backend.encode(
            prompt=h_prompt,
            negative_prompt=negative_prompt if caps.supports_negative else "",
            target_w=out_w,
            target_h=out_h,
            enc_resolution=enc_res,
            image_list=[pil_to_tensor(opt_pil)],
        )
        sd_kw = {
            "positive": h_pos,
            "negative": h_neg,
            "latent": h_lat,
            "target_w": out_w,
            "target_h": out_h,
            "enc_resolution": enc_res,
            "seed": (int(seed) + 911) & 0xFFFFFFFFFFFFFFFF,
            "steps": h_steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": 1.0,
            "preview_mode": preview_mode,
        }
        try:
            sig = inspect.signature(backend.sample_and_decode)
            if "allow_snapback" in sig.parameters:
                sd_kw["allow_snapback"] = False
        except Exception:
            pass

        _, harm_pil, _, _ = backend.sample_and_decode(**sd_kw)
        if harm_pil.size != (out_w, out_h):
            harm_pil = harm_pil.resize((out_w, out_h), Image.Resampling.LANCZOS)
        harm_rgb = np.asarray(harm_pil.convert("RGB"), dtype=np.float32)

        # 1) Sub-pixel ECC registration on the unmasked background so alignment error is < 0.2px
        unmasked_bg = (subj_mask < 0.05) & (apron_mask < 0.05)
        if int(unmasked_bg.sum()) >= 256:
            w_ecc, mae_b, mae_a, ecc_desc = _estimate_crop_ecc_matrix(opt_rgb, harm_rgb, unmasked_bg)
            if w_ecc is not None:
                print(
                    f"[ComfyUI-jvXimage-editor] Final Harmonize ECC aligned ({ecc_desc}): "
                    f"MAE {mae_b:.2f} -> {mae_a:.2f}"
                )
                harm_rgb = np.clip(
                    cv2.warpAffine(
                        harm_rgb,
                        w_ecc,
                        (out_w, out_h),
                        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE,
                    ),
                    0.0,
                    255.0,
                ).astype(np.float32)

        # 2) Edge-Guided Relighting Transfer inside `subj_mask` (preserves 100% of crisp high-res crop details!)
        opt_luma = opt_rgb[:, :, 0] * 0.2126 + opt_rgb[:, :, 1] * 0.7152 + opt_rgb[:, :, 2] * 0.0722
        harm_luma = harm_rgb[:, :, 0] * 0.2126 + harm_rgb[:, :, 1] * 0.7152 + harm_rgb[:, :, 2] * 0.0722
        opt_luma_s = cv2.GaussianBlur(opt_luma, (7, 7), 2.0, borderType=cv2.BORDER_REPLICATE)
        harm_luma_s = cv2.GaussianBlur(harm_luma, (7, 7), 2.0, borderType=cv2.BORDER_REPLICATE)
        luma_gap = np.abs(harm_luma_s - opt_luma_s)
        # Gate out accidental structural drift while accepting directional shading / sunlight / AO shifts
        struct_agree = np.clip(1.0 - np.maximum(0.0, luma_gap - 52.0) / 48.0, 0.0, 1.0).astype(np.float32)

        raw_delta = (harm_rgb - opt_rgb) * struct_agree[:, :, None]
        guided_delta = _joint_edge_guided_smooth(
            delta_rgb=raw_delta,
            guide_rgb=opt_rgb,
            sigma_space=max(10.0, min(26.0, float(min(out_w, out_h)) * 0.022)),
            sigma_color=26.0,
        )
        guided_delta = np.clip(guided_delta, -max_d, max_d)

        res_rgb = opt_rgb + guided_delta * (subj_mask[:, :, None] * relight_str)

        # Subtle direct edge-blend right on the 3px silhouette rim where structurally aligned
        rim_direct_w = (rim_mask * subj_mask * struct_agree * (0.18 if mode == "subtle" else (0.32 if mode == "strong" else 0.25)))[:, :, None]
        res_rgb = res_rgb * (1.0 - rim_direct_w) + harm_rgb * rim_direct_w

        # 3) Cast Shadow, Contact AO & Surface Reflection Transfer in `apron_mask` (outside subjects)
        apron_eff = apron_mask * (1.0 - subj_mask)
        if float(apron_eff.max()) > 0.01:
            d_lum_apron = harm_luma - opt_luma
            # Full transfer for ground darkening (cast shadows / contact AO) & gentle color reflection;
            # exponential suppression of bright spikes so stray objects never appear on the road/floor
            bright_excess = np.maximum(0.0, d_lum_apron - 4.0)
            shadow_gate = np.exp(-((bright_excess / 13.0) ** 2)).astype(np.float32)
            apron_delta = np.clip(harm_rgb - opt_rgb, -78.0, 16.0)
            res_rgb = res_rgb + apron_delta * (apron_eff * shadow_gate * shadow_str)[:, :, None]

        out_u8 = np.clip(res_rgb, 0.0, 255.0).astype(np.uint8)
        log = f"[Final Harmonize ({mode}, {h_steps} steps) • relit & grounded {len(comp_records)} placed region(s)]"
        print(f"[ComfyUI-jvXimage-editor] {log}")
        return Image.fromarray(out_u8, mode="RGB"), log
    except Exception as e:
        print(f"[ComfyUI-jvXimage-editor] Final Harmonize AI pass skipped ({e}); keeping optical harmonize.")
        log = f"[Final Harmonize ({mode} • optical-fallback) • integrated {len(comp_records)} placed region(s)]"
        return opt_pil, log
