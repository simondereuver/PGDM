from __future__ import annotations

from typing import Any

import numpy as np

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )
except Exception as e:
    raise RuntimeError("sympy is required for symbolic recovery diagnostics") from e


_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)


def _normalize_expr_string(expr: str) -> str:
    expr = str(expr).strip()
    if expr == "":
        return expr

    expr = expr.replace("^", "**")
    replacements = {
        "_safe_neg": "neg",
        "safe_neg": "neg",
        "_safe_div": "div",
        "safe_div": "div",
        "protected_div": "div",
        "protected_sqrt": "sqrt",
        "protected_square": "square",
    }
    for old, new in replacements.items():
        expr = expr.replace(old, new)
    return expr


def _base_locals() -> dict[str, Any]:
    return {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b,
        "neg": lambda a: -a,
        "pow": lambda a, b: a**b,
        "square": lambda a: a**2,
        "Abs": sp.Abs,
        "sqrt": sp.sqrt,
        "sin": sp.sin,
        "cos": sp.cos,
        "exp": sp.exp,
        "log": sp.log,
    }


def parse_symbolic_expression(expr_str: str, symbol_map: dict[str, sp.Symbol]) -> sp.Expr:
    expr = _normalize_expr_string(expr_str)
    if expr == "":
        raise ValueError("Empty equation string")

    local_dict = _base_locals()
    local_dict.update(symbol_map)

    return parse_expr(
        expr,
        local_dict=local_dict,
        transformations=_TRANSFORMS,
        evaluate=True,
    )


def _safe_numeric_expr(expr: sp.Expr, symbols: list[sp.Symbol], values: dict[str, np.ndarray]) -> np.ndarray:
    fn = sp.lambdify(symbols, expr, modules="numpy")
    out = fn(*[values[str(s)] for s in symbols])
    out = np.asarray(out, dtype=np.float64)
    if out.ndim == 0:
        out = np.full_like(values[str(symbols[0])], float(out), dtype=np.float64)
    return out


def gravity_expected_equation_string(*, G_value: float = 1.0) -> str:
    # Simplified transformed target: y = -G*m/Phi.
    # Solver: Phi = -G*m/sqrt(dx^2 + dy^2 + eps^2)
    # Therefore: y = sqrt(dx^2 + dy^2 + eps^2).
    # Feature mapping: x0=dx, x1=dy, x2=eps.
    return "sqrt(x0*x0 + x1*x1 + x2*x2)"


def gravity_feature_names() -> list[str]:
    return ["x0", "x1", "x2"]


def evaluate_gravity_exact_recovery(
    equation_str: str,
    *,
    G_value: float = 1.0,
    coeff_tol: float = 0.05,
    residual_tol: float = 1e-6,
    n_samples: int = 256,
    random_seed: int = 0,
) -> dict[str, Any]:
    x0, x1, x2 = sp.symbols("x0 x1 x2", real=True)

    symbol_map = {
        "x0": x0,
        "x1": x1,
        "x2": x2,
        "dx": x0,
        "dy": x1,
        "eps": x2,
        "softening": x2,
        "X0": x0,
        "X1": x1,
        "X2": x2,
        "DX": x0,
        "DY": x1,
        "EPS": x2,
        "ARG0": x0,
        "ARG1": x1,
        "ARG2": x2,
    }

    target = sp.sqrt(x0**2 + x1**2 + x2**2)

    try:
        expr = parse_symbolic_expression(equation_str, symbol_map)
        diff = sp.simplify(sp.expand(expr - target))
        if bool(diff == 0):
            return {
                "exact_recovery": True,
                "parse_ok": True,
                "symbolic_exact": True,
                "scale_estimate": 1.0,
                "residual_rel": 0.0,
                "target_equation": gravity_expected_equation_string(G_value=G_value),
            }

        rng = np.random.default_rng(int(random_seed))
        vals = {
            "x0": rng.uniform(-127.0, 127.0, size=int(n_samples)),
            "x1": rng.uniform(-127.0, 127.0, size=int(n_samples)),
            "x2": rng.uniform(3.5, 7.0, size=int(n_samples)),
        }
        symbols = [x0, x1, x2]
        expr_v = _safe_numeric_expr(expr, symbols, vals)
        tgt_v = _safe_numeric_expr(target, symbols, vals)

        if not np.isfinite(expr_v).all() or not np.isfinite(tgt_v).all():
            return {
                "exact_recovery": False,
                "parse_ok": True,
                "symbolic_exact": False,
                "scale_estimate": float("nan"),
                "residual_rel": float("inf"),
                "target_equation": gravity_expected_equation_string(G_value=G_value),
            }

        denom = float(np.dot(tgt_v, tgt_v))
        if denom <= 1e-20:
            return {
                "exact_recovery": False,
                "parse_ok": True,
                "symbolic_exact": False,
                "scale_estimate": float("nan"),
                "residual_rel": float("inf"),
                "target_equation": gravity_expected_equation_string(G_value=G_value),
            }

        c_hat = float(np.dot(expr_v, tgt_v) / denom)
        residual = expr_v - c_hat * tgt_v
        residual_rel = float(np.linalg.norm(residual) / (np.linalg.norm(tgt_v) + 1e-12))
        ok = (abs(c_hat - 1.0) <= float(coeff_tol)) and (residual_rel <= float(residual_tol))
        return {
            "exact_recovery": bool(ok),
            "parse_ok": True,
            "symbolic_exact": False,
            "scale_estimate": c_hat,
            "residual_rel": residual_rel,
            "target_equation": gravity_expected_equation_string(G_value=G_value),
        }
    except Exception:
        return {
            "exact_recovery": False,
            "parse_ok": False,
            "symbolic_exact": False,
            "scale_estimate": float("nan"),
            "residual_rel": float("inf"),
            "target_equation": gravity_expected_equation_string(G_value=G_value),
        }
