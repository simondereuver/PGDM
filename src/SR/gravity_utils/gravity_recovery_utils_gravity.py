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


def gravity_expected_equation_string(*, G_value: float = 1.0, include_softening: bool) -> str:
    if include_softening:
        if abs(float(G_value) - 1.0) < 1e-12:
            return "-x0/sqrt(x1**2 + x2**2 + x3**2)"
        return f"-{float(G_value)}*x0/sqrt(x1**2 + x2**2 + x3**2)"

    if abs(float(G_value) - 1.0) < 1e-12:
        return "-x0/sqrt(x1**2 + x2**2)"
    return f"-{float(G_value)}*x0/sqrt(x1**2 + x2**2)"


def gravity_feature_names(*, include_softening: bool) -> list[str]:
    if include_softening:
        return ["mass", "x_rel", "y_rel", "softening"]
    return ["mass", "x_rel", "y_rel"]


def evaluate_gravity_exact_recovery(
    equation_str: str,
    *,
    G_value: float = 1.0,
    include_softening: bool,
    coeff_tol: float = 0.05,
    residual_tol: float = 1e-6,
    n_samples: int = 256,
    random_seed: int = 0,
) -> dict[str, Any]:
    x0, x1, x2, x3 = sp.symbols("x0 x1 x2 x3", real=True)

    symbol_map = {
        "x0": x0,
        "x1": x1,
        "x2": x2,
        "x3": x3,
        "X0": x0,
        "X1": x1,
        "X2": x2,
        "X3": x3,
        "ARG0": x0,
        "ARG1": x1,
        "ARG2": x2,
        "ARG3": x3,
        "m": x0,
        "x_rel": x1,
        "y_rel": x2,
        "eps": x3,
        "softening": x3,
    }

    if include_softening:
        target = -float(G_value) * x0 / sp.sqrt(x1**2 + x2**2 + x3**2)
    else:
        target = -float(G_value) * x0 / sp.sqrt(x1**2 + x2**2)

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
                "target_equation": gravity_expected_equation_string(G_value=G_value, include_softening=include_softening),
            }

        rng = np.random.default_rng(int(random_seed))
        vals = {
            "x0": rng.uniform(20.0, 80.0, size=int(n_samples)),
            "x1": rng.uniform(-64.0, 64.0, size=int(n_samples)),
            "x2": rng.uniform(-64.0, 64.0, size=int(n_samples)),
            "x3": rng.uniform(3.5, 7.0, size=int(n_samples)),
        }
        if not include_softening:
            # Avoid evaluating too close to the singularity in the unsoftened target.
            tiny = (vals["x1"] ** 2 + vals["x2"] ** 2) < (4.0 ** 2)
            vals["x1"][tiny] += 4.0
            vals["x2"][tiny] += 4.0
            symbols = [x0, x1, x2]
        else:
            symbols = [x0, x1, x2, x3]

        expr_v = _safe_numeric_expr(expr, symbols, vals)
        tgt_v = _safe_numeric_expr(target, symbols, vals)

        if not np.isfinite(expr_v).all() or not np.isfinite(tgt_v).all():
            return {
                "exact_recovery": False,
                "parse_ok": True,
                "symbolic_exact": False,
                "scale_estimate": float("nan"),
                "residual_rel": float("inf"),
                "target_equation": gravity_expected_equation_string(G_value=G_value, include_softening=include_softening),
            }

        denom = float(np.dot(tgt_v, tgt_v))
        if denom <= 1e-20:
            return {
                "exact_recovery": False,
                "parse_ok": True,
                "symbolic_exact": False,
                "scale_estimate": float("nan"),
                "residual_rel": float("inf"),
                "target_equation": gravity_expected_equation_string(G_value=G_value, include_softening=include_softening),
            }

        c_hat = float(np.dot(expr_v, tgt_v) / denom)
        residual = expr_v - c_hat * tgt_v
        residual_rel = float(np.linalg.norm(residual) / (np.linalg.norm(tgt_v) + 1e-12))
        exact = abs(c_hat - 1.0) <= float(coeff_tol) and residual_rel <= float(residual_tol)
        return {
            "exact_recovery": bool(exact),
            "parse_ok": True,
            "symbolic_exact": False,
            "scale_estimate": float(c_hat),
            "residual_rel": float(residual_rel),
            "target_equation": gravity_expected_equation_string(G_value=G_value, include_softening=include_softening),
        }
    except Exception:
        return {
            "exact_recovery": False,
            "parse_ok": False,
            "symbolic_exact": False,
            "scale_estimate": float("nan"),
            "residual_rel": float("inf"),
            "target_equation": gravity_expected_equation_string(G_value=G_value, include_softening=include_softening),
        }
