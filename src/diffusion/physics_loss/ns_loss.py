"""
Torch-native MAC face unpacking helpers and packed-face physics loss for NS equations.

Used by train_ldm_ns.py through the physics_loss_fn(x0_hat, cond, aux=...) hook.
"""

import torch
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


def unpack_packed_face_tensor(
    x_packed: torch.Tensor, H: int, W: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Unpack a packed face tensor into u and v face components.

    Args:
        x_packed: shape (B, 2, T, Hp, Wp) packed velocity tensor
                  channel 0: u_faces stored in [0:H, 0:W+1]
                  channel 1: v_faces stored in [0:H+1, 0:W]
        H: physical height (number of center cells in y)
        W: physical width (number of center cells in x)

    Returns:
        u_faces: shape (B, T, H, W+1) - u-component horizontal face velocities
        v_faces: shape (B, T, H+1, W) - v-component vertical face velocities
    """
    assert x_packed.shape[1] == 2, f"Expected 2 channels, got {x_packed.shape[1]}"
    B, _, T, Hp, Wp = x_packed.shape

    # Channel 0: u_faces stored in [0:H, 0:W+1]
    u_faces = x_packed[:, 0, :, :H, : W + 1]  # (B, T, H, W+1)

    # Channel 1: v_faces stored in [0:H+1, 0:W]
    v_faces = x_packed[:, 1, :, : H + 1, :W]  # (B, T, H+1, W)

    return u_faces, v_faces


def center_mask_to_face_solid_masks_torch(mask_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert center obstacle mask to face solid masks.

    Packing logic:
      - Interior faces (not on domain boundary) are solid if either adjacent center is solid
      - Boundary faces inherit solidity from adjacent center cell

    Args:
        mask_c: center obstacle mask, shape (B, 1, H, W) or (B, H, W)
                mask_c[..., i, j] = 1.0 if cell (i, j) is solid, 0 if fluid

    Returns:
        solid_u: shape (B, H, W+1) bool mask for u-faces (True = solid)
        solid_v: shape (B, H+1, W) bool mask for v-faces (True = solid)
    """
    # Normalize to (B, H, W)
    if mask_c.ndim == 4:
        mask_c = mask_c.squeeze(1)

    assert mask_c.ndim == 3, f"Expected shape (B, H, W), got {mask_c.shape}"
    B, H, W = mask_c.shape

    # Convert to bool: > 0.5 means solid
    is_solid = mask_c > 0.5  # (B, H, W)

    # solid_u: (B, H, W+1)
    # u-faces separate centers along x-axis
    # u_faces[:, i, 0] is left boundary (inherits center[i, 0])
    # u_faces[:, i, j] for j in [1, W-1] are interior (OR of adjacent centers)
    # u_faces[:, i, W] is right boundary (inherits center[i, W-1])
    solid_u = torch.zeros(B, H, W + 1, dtype=torch.bool, device=mask_c.device)
    solid_u[:, :, 0] = is_solid[:, :, 0]  # Left boundary

    for j in range(1, W):
        solid_u[:, :, j] = is_solid[:, :, j - 1] | is_solid[:, :, j]  # Interior: OR

    solid_u[:, :, W] = is_solid[:, :, W - 1]  # Right boundary

    # solid_v: (B, H+1, W)
    # v-faces separate centers along y-axis
    # v_faces[:, 0, j] is top boundary (inherits center[0, j])
    # v_faces[:, i, j] for i in [1, H-1] are interior (OR of adjacent centers)
    # v_faces[:, H, j] is bottom boundary (inherits center[H-1, j])
    solid_v = torch.zeros(B, H + 1, W, dtype=torch.bool, device=mask_c.device)
    solid_v[:, 0, :] = is_solid[:, 0, :]  # Top boundary

    for i in range(1, H):
        solid_v[:, i, :] = is_solid[:, i - 1, :] | is_solid[:, i, :]  # Interior: OR

    solid_v[:, H, :] = is_solid[:, H - 1, :]  # Bottom boundary

    return solid_u, solid_v


def div_mac_torch(u_faces: torch.Tensor, v_faces: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    """
    Compute MAC divergence on a staggered grid.

    Divergence at cell center (i, j):
      div = du/dx + dv/dy
      where du/dx = (u_right - u_left) / dx
            dv/dy = (v_bottom - v_top) / dy

    Args:
        u_faces: shape (B, T, H, W+1) - horizontal velocity on u-faces
        v_faces: shape (B, T, H+1, W) - vertical velocity on v-faces
        dx: grid spacing in x
        dy: grid spacing in y

    Returns:
        div: shape (B, T, H, W) - divergence at center points
    """
    B, T, H, W_plus_1 = u_faces.shape
    W = W_plus_1 - 1

    # du/dx: difference of u across x at each center
    # u_faces[:, :, i, j] and u_faces[:, :, i, j+1] surround center[:, i, j]
    du_dx = (u_faces[:, :, :, 1:] - u_faces[:, :, :, :-1]) / dx  # (B, T, H, W)

    # dv/dy: difference of v across y at each center
    # v_faces[:, :, i, j] and v_faces[:, :, i+1, j] surround center[:, i, j]
    dv_dy = (v_faces[:, :, 1:, :] - v_faces[:, :, :-1, :]) / dy  # (B, T, H, W)

    div = du_dx + dv_dy  # (B, T, H, W)

    return div


def ns_face_physics_losses_from_packed(
    x_packed: torch.Tensor,
    center_mask: torch.Tensor,
    inflow_map: torch.Tensor,
    dx: float,
    dy: float,
    wall_weight: float = 1.0,
    inflow_weight: float = 1.0,
    solid_weight: float = 1.0,
    div_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    Compute NS physics losses from a packed face tensor.

    Args:
        x_packed: shape (B, 2, T, Hp, Wp) - packed velocity faces in physical units
        center_mask: shape (B, 1, H, W) or (B, H, W) - center obstacle mask
        inflow_map: shape (B, 1, H, W) or (B, H, W) - inflow velocity specification at left boundary
        dx: grid spacing in x
        dy: grid spacing in y
        wall_weight: weight for wall BC loss (top/bottom no-slip)
        inflow_weight: weight for inflow BC loss (left boundary)
        solid_weight: weight for solid face loss (no penetration in obstacle)
        div_weight: weight for divergence loss (continuity)

    Returns:
        dict with scalar loss components:
          "div_loss": divergence MSE on fluid cells
          "solid_loss": squared velocity on solid faces
          "wall_loss": squared velocity at top/bottom walls (no-slip)
          "inflow_loss": deviation from inflow profile at left boundary
          "total_loss": weighted sum of all losses
    """
    # Normalize center_mask and inflow_map to (B, H, W)
    if center_mask.ndim == 4:
        center_mask = center_mask.squeeze(1)
    if inflow_map.ndim == 4:
        inflow_map = inflow_map.squeeze(1)

    assert center_mask.ndim == 3, f"Expected center_mask (B, H, W), got {center_mask.shape}"
    assert inflow_map.ndim == 3, f"Expected inflow_map (B, H, W), got {inflow_map.shape}"

    B, H, W = center_mask.shape

    # Unpack velocity fields
    u_faces, v_faces = unpack_packed_face_tensor(x_packed, H, W)
    # u_faces: (B, T, H, W+1)
    # v_faces: (B, T, H+1, W)
    T = u_faces.shape[1]

    # Get solid masks
    solid_u, solid_v = center_mask_to_face_solid_masks_torch(center_mask.unsqueeze(1))
    # solid_u: (B, H, W+1) bool
    # solid_v: (B, H+1, W) bool

    # Create fluid mask at centers (inverse of center_mask)
    fluid_mask = center_mask < 0.5  # (B, H, W) bool

    # ========== DIVERGENCE LOSS ==========
    # Only on fluid cells (continuity constraint)
    div = div_mac_torch(u_faces, v_faces, dx, dy)  # (B, T, H, W)
    div_loss_per_point = div ** 2

    # Broadcast fluid_mask to (B, T, H, W) and mask
    fluid_mask_expanded = fluid_mask.unsqueeze(1).expand(B, T, H, W)  # (B, T, H, W)
    div_loss = (div_loss_per_point * fluid_mask_expanded).mean()

    # ========== SOLID FACE LOSS ==========
    # Penalize squared velocity on solid faces (no penetration)
    solid_u_expanded = solid_u.unsqueeze(1).expand(B, T, H, W + 1)  # (B, T, H, W+1)
    solid_v_expanded = solid_v.unsqueeze(1).expand(B, T, H + 1, W)  # (B, T, H+1, W)

    solid_loss_u = (u_faces ** 2 * solid_u_expanded).mean()
    solid_loss_v = (v_faces ** 2 * solid_v_expanded).mean()
    solid_loss = solid_loss_u + solid_loss_v

    # ========== WALL BC LOSS (no-slip at top/bottom) ==========
    # Top and bottom rows of domain should have zero velocity
    wall_loss_u = (u_faces[:, :, 0, :] ** 2).mean() + (u_faces[:, :, -1, :] ** 2).mean()
    wall_loss_v = (v_faces[:, :, 0, :] ** 2).mean() + (v_faces[:, :, -1, :] ** 2).mean()
    wall_loss = wall_loss_u + wall_loss_v

    # ========== INFLOW BC LOSS ==========
    # Left boundary: u should match inflow profile, v should be zero
    # u_faces[:, :, :, 0] is left boundary u (shape B, T, H)
    # v_faces[:, :, :, 0] is left boundary v (shape B, T, H+1)

    u_left = u_faces[:, :, :, 0]  # (B, T, H)
    inflow_u_target = inflow_map.unsqueeze(1).expand(B, T, H)  # (B, T, H)
    inflow_loss_u = ((u_left - inflow_u_target) ** 2).mean()

    v_left = v_faces[:, :, :, 0]  # (B, T, H+1)
    inflow_loss_v = (v_left ** 2).mean()

    inflow_loss = inflow_loss_u + inflow_loss_v

    # ========== TOTAL LOSS ==========
    total_loss = (
        div_weight * div_loss
        + solid_weight * solid_loss
        + wall_weight * wall_loss
        + inflow_weight * inflow_loss
    )

    return {
        "div_loss": div_loss,
        "solid_loss": solid_loss,
        "wall_loss": wall_loss,
        "inflow_loss": inflow_loss,
        "total_loss": total_loss,
    }


def make_ns_face_physics_loss_fn(
    dx: float,
    dy: float,
    *,
    wall_weight: float = 1.0,
    inflow_weight: float = 1.0,
    solid_weight: float = 1.0,
    div_weight: float = 1.0,
):
    """
    Create a physics loss function compatible with the training hook.

    Args:
        dx: grid spacing in x
        dy: grid spacing in y
        wall_weight: weight for wall BC loss
        inflow_weight: weight for inflow BC loss
        solid_weight: weight for solid face loss
        div_weight: weight for divergence loss

    Returns:
        physics_loss_fn(x0_hat, cond, aux=None) -> scalar loss tensor
          Compatible with: physics_loss_fn(x0_hat, cond, aux=None)
    """

    def physics_loss_fn(
        x0_hat: torch.Tensor, cond: dict, aux: Optional[dict] = None
    ) -> torch.Tensor:
        """
        Compute physics loss expected by training hook.

        Args:
            x0_hat: predicted x0, shape (B, 2, T, Hp, Wp) in physical units (m/s)
            cond: conditioning dict with "maps" key
                  cond["maps"] shape (B, Cc, H, W) where:
                    channel 0: center obstacle mask
                    channel 2: inflow map (u-velocity profile at left boundary)
            aux: optional auxiliary data (unused)

        Returns:
            scalar loss value
        """
        maps = cond["maps"]  # (B, Cc, H, W)
        center_mask = maps[:, 0:1, :, :]  # (B, 1, H, W)
        inflow_map = maps[:, 2:3, :, :]  # (B, 1, H, W)

        losses = ns_face_physics_losses_from_packed(
            x0_hat,
            center_mask,
            inflow_map,
            dx,
            dy,
            wall_weight=wall_weight,
            inflow_weight=inflow_weight,
            solid_weight=solid_weight,
            div_weight=div_weight,
        )

        return losses["total_loss"]

    return physics_loss_fn


if __name__ == "__main__":
    # Self-check with fake tensors
    B, T, H, W = 2, 3, 4, 5
    Hp, Wp = H, W

    print("Testing NS face physics loss components...\n")

    # Test 1: unpack_packed_face_tensor
    x_packed = torch.randn(B, 2, T, Hp, Wp)
    u_faces, v_faces = unpack_packed_face_tensor(x_packed, H, W)
    assert u_faces.shape == (B, T, H, W + 1), f"u_faces shape mismatch: {u_faces.shape}"
    assert v_faces.shape == (B, T, H + 1, W), f"v_faces shape mismatch: {v_faces.shape}"
    print("✓ unpack_packed_face_tensor: OK")

    # Test 2: center_mask_to_face_solid_masks_torch
    center_mask = torch.randint(0, 2, (B, H, W), dtype=torch.float32)
    inflow_map = torch.rand(B, H)

    solid_u, solid_v = center_mask_to_face_solid_masks_torch(center_mask.unsqueeze(1))
    assert solid_u.shape == (B, H, W + 1), f"solid_u shape mismatch: {solid_u.shape}"
    assert solid_v.shape == (B, H + 1, W), f"solid_v shape mismatch: {solid_v.shape}"
    print("✓ center_mask_to_face_solid_masks_torch: OK")

    # Test 3: div_mac_torch
    div = div_mac_torch(u_faces, v_faces, dx=1.0, dy=1.0)
    assert div.shape == (B, T, H, W), f"div shape mismatch: {div.shape}"
    print("✓ div_mac_torch: OK")

    # Test 4: ns_face_physics_losses_from_packed
    losses = ns_face_physics_losses_from_packed(
        x_packed,
        center_mask.unsqueeze(1),
        inflow_map.unsqueeze(1),
        dx=1.0,
        dy=1.0,
    )
    assert "total_loss" in losses
    assert losses["total_loss"].dim() == 0, "total_loss should be scalar"
    assert "div_loss" in losses
    assert "solid_loss" in losses
    assert "wall_loss" in losses
    assert "inflow_loss" in losses
    print("✓ ns_face_physics_losses_from_packed: OK")

    # Test 5: make_ns_face_physics_loss_fn
    physics_loss_fn = make_ns_face_physics_loss_fn(dx=1.0, dy=1.0)
    Cc = 4
    cond = {
        "maps": torch.cat(
            [
                center_mask.unsqueeze(1),  # channel 0
                torch.zeros(B, 1, H, W),  # channel 1
                inflow_map.unsqueeze(1).expand(B, 1, -1, -1),  # channel 2
                torch.zeros(B, 1, H, W),  # channel 3
            ],
            dim=1,
        )
    }
    loss = physics_loss_fn(x_packed, cond)
    assert loss.dim() == 0, "physics_loss_fn should return scalar"
    print("✓ make_ns_face_physics_loss_fn: OK")

    print("\n✓ All self-checks passed!")
