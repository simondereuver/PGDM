from __future__ import annotations

import numpy as np


def minimal_face_canvas_hw(H: int, W: int) -> tuple[int, int]:
    """Return the minimal common MAC face canvas size for center grid (H, W)."""
    if H < 1 or W < 1:
        raise ValueError(f"H and W must be >= 1, got H={H}, W={W}")
    return H + 1, W + 1


def resolve_face_canvas_hw(
    H: int,
    W: int,
    pad_to_hw: tuple[int, int] | None = None,
    pad_multiple: int | None = None,
) -> tuple[int, int]:
    """Resolve target canvas size from minimal MAC canvas with optional extra padding."""
    base_h, base_w = minimal_face_canvas_hw(H, W)

    if pad_to_hw is not None and pad_multiple is not None:
        raise ValueError("Provide at most one of pad_to_hw or pad_multiple")

    if pad_to_hw is not None:
        Hp, Wp = int(pad_to_hw[0]), int(pad_to_hw[1])
        if Hp < base_h or Wp < base_w:
            raise ValueError(
                f"pad_to_hw must be >= minimal canvas ({base_h}, {base_w}), got ({Hp}, {Wp})"
            )
        return Hp, Wp

    if pad_multiple is not None:
        m = int(pad_multiple)
        if m < 1:
            raise ValueError(f"pad_multiple must be >= 1, got {m}")

        def _round_up(x: int, mult: int) -> int:
            return ((x + mult - 1) // mult) * mult

        return _round_up(base_h, m), _round_up(base_w, m)

    return base_h, base_w

def pack_uv_faces_and_pressure(
    u_faces_obs: np.ndarray,   # (T,H,W+1)
    v_faces_obs: np.ndarray,   # (T,H+1,W)
    p_obs: np.ndarray,         # (T,H,W)
    *,
    pad_to_hw: tuple[int, int] | None = None,
    pad_multiple: int | None = None,
    dtype=np.float32,
) -> np.ndarray:
    """
    Returns packed tensor of shape (T,3,Hp,Wp):
      ch0 = u_faces at [:H, :W+1]
      ch1 = v_faces at [:H+1, :W]
      ch2 = p_center at [:H, :W]
    """
    T, H, Wp_u = u_faces_obs.shape
    T2, Hp_v, W = v_faces_obs.shape
    T3, Hp, Wp = p_obs.shape

    assert T == T2 == T3
    assert Wp_u == W + 1
    assert Hp_v == H + 1
    assert Hp == H and Wp == W

    need_h = max(H, H + 1, H)
    need_w = max(W + 1, W, W)

    if pad_to_hw is not None:
        Hp_canvas = max(int(pad_to_hw[0]), need_h)
        Wp_canvas = max(int(pad_to_hw[1]), need_w)
    else:
        Hp_canvas = need_h
        Wp_canvas = need_w

    if pad_multiple is not None:
        m = int(pad_multiple)
        Hp_canvas = ((Hp_canvas + m - 1) // m) * m
        Wp_canvas = ((Wp_canvas + m - 1) // m) * m

    out = np.zeros((T, 3, Hp_canvas, Wp_canvas), dtype=dtype)
    out[:, 0, :H,   :W + 1] = u_faces_obs.astype(dtype, copy=False)
    out[:, 1, :H+1, :W    ] = v_faces_obs.astype(dtype, copy=False)
    out[:, 2, :H,   :W    ] = p_obs.astype(dtype, copy=False)
    return out


def build_uv_faces_p_valid_masks(
    H: int,
    W: int,
    *,
    pad_to_hw: tuple[int, int] | None = None,
    pad_multiple: int | None = None,
    dtype=np.float32,
) -> np.ndarray:
    """
    Returns valid mask of shape (3,Hp,Wp)
    """
    need_h = max(H, H + 1, H)
    need_w = max(W + 1, W, W)

    if pad_to_hw is not None:
        Hp_canvas = max(int(pad_to_hw[0]), need_h)
        Wp_canvas = max(int(pad_to_hw[1]), need_w)
    else:
        Hp_canvas = need_h
        Wp_canvas = need_w

    if pad_multiple is not None:
        m = int(pad_multiple)
        Hp_canvas = ((Hp_canvas + m - 1) // m) * m
        Wp_canvas = ((Wp_canvas + m - 1) // m) * m

    valid = np.zeros((3, Hp_canvas, Wp_canvas), dtype=dtype)
    valid[0, :H,   :W + 1] = 1.0
    valid[1, :H+1, :W    ] = 1.0
    valid[2, :H,   :W    ] = 1.0
    return valid

def pack_uv_faces_to_canvas(
    u_faces: np.ndarray,
    v_faces: np.ndarray,
    *,
    pad_to_hw: tuple[int, int] | None = None,
    pad_multiple: int | None = None,
    fill_value: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """Pack native MAC faces into a 2-channel common canvas."""
    if u_faces.ndim != 3 or v_faces.ndim != 3:
        raise ValueError(
            f"Expected u_faces and v_faces with ndim=3, got {u_faces.ndim} and {v_faces.ndim}"
        )

    Tu, Hu, Wu1 = u_faces.shape
    Tv, Hv1, Wv = v_faces.shape
    if Tu != Tv:
        raise ValueError(f"Time dimension mismatch: u_faces T={Tu}, v_faces T={Tv}")

    H = Hu
    W = Wv
    if Wu1 != W + 1:
        raise ValueError(f"u_faces shape must be (T,H,W+1), got {u_faces.shape}")
    if Hv1 != H + 1:
        raise ValueError(f"v_faces shape must be (T,H+1,W), got {v_faces.shape}")

    Hp, Wp = resolve_face_canvas_hw(H, W, pad_to_hw=pad_to_hw, pad_multiple=pad_multiple)

    x_packed = np.full((Tu, 2, Hp, Wp), fill_value=fill_value, dtype=np.float32)
    x_packed[:, 0, 0:H, 0 : W + 1] = np.asarray(u_faces, dtype=np.float32)
    x_packed[:, 1, 0 : H + 1, 0:W] = np.asarray(v_faces, dtype=np.float32)

    base_h, base_w = minimal_face_canvas_hw(H, W)
    meta = {
        "native_hw": [int(H), int(W)],
        "u_native_hw": [int(H), int(W + 1)],
        "v_native_hw": [int(H + 1), int(W)],
        "canvas_hw": [int(Hp), int(Wp)],
        "u_slice_hw": [int(H), int(W + 1)],
        "v_slice_hw": [int(H + 1), int(W)],
        "extra_padding_applied": bool((Hp != base_h) or (Wp != base_w)),
    }
    return x_packed, meta


def unpack_canvas_to_uv_faces(x_packed: np.ndarray, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack native MAC faces from packed canvas for shape (T,2,Hp,Wp) or (B,T,2,Hp,Wp)."""
    if x_packed.ndim not in (4, 5):
        raise ValueError(f"x_packed must have ndim 4 or 5, got {x_packed.ndim}")

    if H < 1 or W < 1:
        raise ValueError(f"H and W must be >= 1, got H={H}, W={W}")

    if x_packed.shape[-3] != 2:
        raise ValueError(f"x_packed channel count must be 2, got {x_packed.shape[-3]}")

    Hp, Wp = x_packed.shape[-2], x_packed.shape[-1]
    base_h, base_w = minimal_face_canvas_hw(H, W)
    if Hp < base_h or Wp < base_w:
        raise ValueError(
            f"Packed canvas too small for native (H,W)=({H},{W}); got (Hp,Wp)=({Hp},{Wp}), "
            f"requires at least ({base_h},{base_w})"
        )

    u_faces = x_packed[..., 0, 0:H, 0 : W + 1]
    v_faces = x_packed[..., 1, 0 : H + 1, 0:W]
    return u_faces, v_faces


def build_face_valid_masks(
    H: int,
    W: int,
    *,
    pad_to_hw: tuple[int, int] | None = None,
    pad_multiple: int | None = None,
    dtype=np.float32,
) -> np.ndarray:
    """Build packed validity masks for u/v face placement on a common canvas."""
    Hp, Wp = resolve_face_canvas_hw(H, W, pad_to_hw=pad_to_hw, pad_multiple=pad_multiple)
    m = np.zeros((2, Hp, Wp), dtype=dtype)
    m[0, 0:H, 0 : W + 1] = 1
    m[1, 0 : H + 1, 0:W] = 1
    return m


def center_obstacle_mask_to_face_solid_masks(mask_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map center obstacle mask (H,W) to face-solid masks for u/v faces."""
    if mask_c.ndim != 2:
        raise ValueError(f"mask_c must have shape (H,W), got {mask_c.shape}")

    mask = np.asarray(mask_c, dtype=bool)
    H, W = mask.shape
    if H < 1 or W < 1:
        raise ValueError(f"mask_c must have positive spatial dims, got {mask.shape}")

    solid_u = np.zeros((H, W + 1), dtype=bool)
    solid_v = np.zeros((H + 1, W), dtype=bool)

    if W > 1:
        solid_u[:, 1:W] = mask[:, :-1] | mask[:, 1:]
    solid_u[:, 0] = mask[:, 0]
    solid_u[:, W] = mask[:, W - 1]

    if H > 1:
        solid_v[1:H, :] = mask[:-1, :] | mask[1:, :]
    solid_v[0, :] = mask[0, :]
    solid_v[H, :] = mask[H - 1, :]

    return solid_u, solid_v


def pack_face_masks_to_canvas(
    u_mask: np.ndarray,
    v_mask: np.ndarray,
    *,
    pad_to_hw: tuple[int, int] | None = None,
    pad_multiple: int | None = None,
    dtype=np.float32,
) -> np.ndarray:
    """Pack native u/v face masks onto a common 2-channel canvas."""
    if u_mask.ndim != 2 or v_mask.ndim != 2:
        raise ValueError(f"u_mask and v_mask must be 2D, got {u_mask.ndim} and {v_mask.ndim}")

    H, Wu1 = u_mask.shape
    Hv1, W = v_mask.shape
    if Wu1 != W + 1:
        raise ValueError(f"u_mask shape must be (H,W+1), got {u_mask.shape}")
    if Hv1 != H + 1:
        raise ValueError(f"v_mask shape must be (H+1,W), got {v_mask.shape}")

    Hp, Wp = resolve_face_canvas_hw(H, W, pad_to_hw=pad_to_hw, pad_multiple=pad_multiple)

    out = np.zeros((2, Hp, Wp), dtype=dtype)
    out[0, 0:H, 0 : W + 1] = np.asarray(u_mask, dtype=dtype)
    out[1, 0 : H + 1, 0:W] = np.asarray(v_mask, dtype=dtype)
    return out


if __name__ == "__main__":
    H, W, T = 5, 7, 3

    u_faces = np.arange(T * H * (W + 1), dtype=np.float32).reshape(T, H, W + 1)
    v_faces = (1000.0 + np.arange(T * (H + 1) * W, dtype=np.float32)).reshape(T, H + 1, W)

    x0, meta0 = pack_uv_faces_to_canvas(u_faces, v_faces)
    print("default pack canvas_hw:", meta0["canvas_hw"], "extra_padding_applied:", meta0["extra_padding_applied"])
    u0, v0 = unpack_canvas_to_uv_faces(x0, H, W)
    assert np.array_equal(u0, u_faces)
    assert np.array_equal(v0, v_faces)
    print("default pack/unpack recovery: OK")

    x1, meta1 = pack_uv_faces_to_canvas(u_faces, v_faces, pad_to_hw=(160, 160))
    print("pad_to_hw pack canvas_hw:", meta1["canvas_hw"], "extra_padding_applied:", meta1["extra_padding_applied"])
    u1, v1 = unpack_canvas_to_uv_faces(x1, H, W)
    assert np.array_equal(u1, u_faces)
    assert np.array_equal(v1, v_faces)
    print("pad_to_hw pack/unpack recovery: OK")

    m0 = build_face_valid_masks(H, W)
    m1 = build_face_valid_masks(H, W, pad_to_hw=(160, 160))
    expected_sum = H * (W + 1) + (H + 1) * W
    assert int(m0.sum()) == expected_sum
    assert int(m1.sum()) == expected_sum
    print("valid mask sums: OK", int(m0.sum()), int(m1.sum()))

    print("ns_face_packing sanity checks passed")

def pack_uv_faces_p_valid_mask_from_obstacle_mask(
    obstacle_mask: np.ndarray,
    *,
    pad_to_hw: tuple[int, int] | None = None,
    pad_multiple: int | None = None,
    dtype=np.float32,
) -> np.ndarray:
    """
    Returns packed valid mask of shape (3,Hp,Wp):
      ch0 = u_face valid only on fluid u-faces
      ch1 = v_face valid only on fluid v-faces
      ch2 = p_center valid only on fluid center cells
    """
    if obstacle_mask.ndim != 2:
        raise ValueError(f"obstacle_mask must be (H,W), got {obstacle_mask.shape}")

    H, W = obstacle_mask.shape
    obstacle_mask = obstacle_mask.astype(bool)

    solid_u, solid_v = center_obstacle_mask_to_face_solid_masks(obstacle_mask)
    fluid_u = (~solid_u).astype(dtype)         # (H, W+1)
    fluid_v = (~solid_v).astype(dtype)         # (H+1, W)
    fluid_p = (~obstacle_mask).astype(dtype)   # (H, W)

    need_h = H + 1
    need_w = W + 1

    if pad_to_hw is not None:
        Hp_canvas = max(int(pad_to_hw[0]), need_h)
        Wp_canvas = max(int(pad_to_hw[1]), need_w)
    else:
        Hp_canvas = need_h
        Wp_canvas = need_w

    if pad_multiple is not None:
        m = int(pad_multiple)
        Hp_canvas = ((Hp_canvas + m - 1) // m) * m
        Wp_canvas = ((Wp_canvas + m - 1) // m) * m

    valid = np.zeros((3, Hp_canvas, Wp_canvas), dtype=dtype)
    valid[0, :H,   :W + 1] = fluid_u
    valid[1, :H+1, :W    ] = fluid_v
    valid[2, :H,   :W    ] = fluid_p
    return valid