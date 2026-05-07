from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from matplotlib.path import Path

from .params import NSParamsMAC

@dataclass(frozen=True)
class ObstacleSpec:
	kind: Literal["circle", "airfoil_naca4"]
	cx: float
	cy: float

	#Circle
	radius: Optional[float] = None

	#Airfoil
	naca: str = "0012"
	chord: float = 0.25
	aoa_deg: float = 0.0
	thickness_scale: Optional[float] = None
	resolution_n: int = 200

def _mask_circle(xc: np.ndarray, yc: np.ndarray, *, cx: float, cy: float, r: float) -> np.ndarray:
	X, Y = np.meshgrid(xc, yc)
	return (((X - cx) ** 2 + (Y - cy) ** 2) <= (r * r)).astype(bool)

def _parse_naca4(naca: str) -> tuple[int, int, int]:
	s = str(naca).strip()
	if len(s) != 4 or (not s.isdigit()):
		raise ValueError(f"naca must be a 4-digit string like '0012'; got {naca!r}")
	m = int(s[0])
	p = int(s[1])
	t = int(s[2:])
	return m, p, t

def _naca4_polygon(
	*,
	naca: str,
	chord: float,
	aoa_deg: float,
	cx: float,
	cy: float,
	resolution_n: int,
	thickness_scale: Optional[float] = None,
) -> np.ndarray:
	"""Generate NACA 4-digit airfoil polygon."""

	if chord <= 0:
		raise ValueError(f"chord must be positive; got {chord}")
	if resolution_n < 50:
		raise ValueError(f"resolution_n too small ({resolution_n}); use >= 50")

	m_digit, p_digit, t_digits = _parse_naca4(naca)
	m = m_digit / 100.0
	p = p_digit / 10.0
	t = t_digits / 100.0
	if thickness_scale is not None:
		t = float(t) * float(thickness_scale)

	beta = np.linspace(0.0, np.pi, resolution_n, dtype=np.float64)
	x = 0.5 * chord * (1.0 - np.cos(beta))
	xc_rel = x / chord

	yt = 5.0 * t * chord * (
		0.2969 * np.sqrt(np.clip(xc_rel, 0.0, 1.0))
		- 0.1260 * xc_rel
		- 0.3516 * (xc_rel**2)
		+ 0.2843 * (xc_rel**3)
		- 0.1015 * (xc_rel**4)
	)

	yc_line = np.zeros_like(xc_rel)
	dyc_dx = np.zeros_like(xc_rel)
	if m > 0 and p > 0:
		i1 = xc_rel < p
		i2 = ~i1
		yc_line[i1] = (m / (p * p)) * (2.0 * p * xc_rel[i1] - xc_rel[i1] ** 2)
		yc_line[i2] = (m / ((1.0 - p) ** 2)) * (
			(1.0 - 2.0 * p) + 2.0 * p * xc_rel[i2] - xc_rel[i2] ** 2
		)

		dyc_dx[i1] = (2.0 * m / (p * p)) * (p - xc_rel[i1])
		dyc_dx[i2] = (2.0 * m / ((1.0 - p) ** 2)) * (p - xc_rel[i2])

	theta = np.arctan(dyc_dx)

	xu = x - yt * np.sin(theta)
	yu = chord * yc_line + yt * np.cos(theta)
	xl = x + yt * np.sin(theta)
	yl = chord * yc_line - yt * np.cos(theta)

	x_poly = np.concatenate([xu[::-1], xl[1:]])
	y_poly = np.concatenate([yu[::-1], yl[1:]])
	poly_local = np.stack([x_poly, y_poly], axis=1)

	ref = np.array([0.25 * chord, 0.0], dtype=np.float64)
	poly = poly_local - ref

	ang = np.deg2rad(float(aoa_deg))
	ca = float(np.cos(ang))
	sa = float(np.sin(ang))
	R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
	poly = (poly @ R.T) + np.array([cx, cy], dtype=np.float64)

	if not np.allclose(poly[0], poly[-1]):
		poly = np.vstack([poly, poly[0]])

	return poly.astype(np.float64)

def _mask_polygon_centers(xc: np.ndarray, yc: np.ndarray, polygon: np.ndarray) -> np.ndarray:
	X, Y = np.meshgrid(xc, yc)
	pts = np.stack([X.ravel(), Y.ravel()], axis=1)
	path = Path(polygon)
	inside = path.contains_points(pts, radius=1e-12)
	return inside.reshape(Y.shape).astype(bool)

def _validate_polygon_in_domain(polygon: np.ndarray, *, lx: float, ly: float) -> None:
	xmin = float(np.min(polygon[:, 0]))
	xmax = float(np.max(polygon[:, 0]))
	ymin = float(np.min(polygon[:, 1]))
	ymax = float(np.max(polygon[:, 1]))

	if xmin < 0.0 or xmax > float(lx) or ymin < 0.0 or ymax > float(ly):
		raise ValueError(
			"Airfoil polygon does not fit inside domain."
			f"Bounds x=[{xmin:g},{xmax:g}] y=[{ymin:g},{ymax:g}] vs domain [0,{lx:g}]x[0,{ly:g}]. "
			"Adjust obstacle_cx/obstacle_cy, chord, or aoa_deg."
		)

def obstacle_factory(params: NSParamsMAC, xc: np.ndarray, yc: np.ndarray) -> np.ndarray:
	"""
	Create an obstacle mask from `params`.
	Returns:
		mask_c: bool array of shape (ny, nx), True for solid.
	"""

	kind = str(getattr(params, "obstacle_kind", "circle"))

	cx = float(params.obstacle_cx)
	cy = float(params.obstacle_cy)

	if kind == "circle":
		r = float(params.obstacle_radius)
		return _mask_circle(xc, yc, cx=cx, cy=cy, r=r)

	if kind == "airfoil_naca4":
		naca = str(getattr(params, "obstacle_naca", "0012"))
		chord = float(getattr(params, "obstacle_chord", 0.25))
		aoa_deg = float(getattr(params, "obstacle_aoa_deg", 0.0))

		spec = ObstacleSpec(
			kind="airfoil_naca4",
			cx=cx,
			cy=cy,
			naca=naca,
			chord=chord,
			aoa_deg=aoa_deg,
		)

		poly = _naca4_polygon(
			naca=spec.naca,
			chord=spec.chord,
			aoa_deg=spec.aoa_deg,
			cx=spec.cx,
			cy=spec.cy,
			resolution_n=spec.resolution_n,
			thickness_scale=spec.thickness_scale,
		)
		_validate_polygon_in_domain(poly, lx=float(params.lx), ly=float(params.ly))
		return _mask_polygon_centers(xc, yc, poly)

	raise ValueError(
		f"Unknown obstacle_kind {kind!r}. Supported: 'circle', 'airfoil_naca4'."
	)
