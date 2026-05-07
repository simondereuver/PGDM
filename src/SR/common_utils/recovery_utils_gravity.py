from __future__ import annotations

import re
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
    """
    Normalize backend-specific helper names into a small canonical set
    before sending the string to SymPy.

    This is especially important for DEAP, which may emit helpers like
    _safe_neg(...) that SymPy parsing does not reliably handle.
    """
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


def evaluate_heat_exact_recovery(
    equation_str: str,
    *,
    component: str,
    coeff_tol: float = 0.05,
    residual_tol: float = 1e-6,
    n_samples: int = 128,
    random_seed: int = 0,
) -> dict[str, Any]:
    dTdx, dTdy, k = sp.symbols("dTdx dTdy k", real=True)

    symbol_map = {
        "dTdx": dTdx,
        "dTdy": dTdy,
        "k": k,
        "x0": dTdx,
        "x1": dTdy,
        "x2": k,
        "X0": dTdx,
        "X1": dTdy,
        "X2": k,
        "ARG0": dTdx,
        "ARG1": dTdy,
        "ARG2": k,
    }

    target = -k * dTdx if component == "qx" else -k * dTdy

    try:
        expr = parse_symbolic_expression(equation_str, symbol_map)

        diff = sp.simplify(sp.expand(expr - target))
        exact_symbolic = bool(diff == 0)

        if exact_symbolic:
            return {
                "exact_recovery": True,
                "parse_ok": True,
                "symbolic_exact": True,
                "scale_estimate": 1.0,
                "residual_rel": 0.0,
            }

        rng = np.random.default_rng(int(random_seed))
        vals = {
            "dTdx": rng.uniform(-2.0, 2.0, size=int(n_samples)),
            "dTdy": rng.uniform(-2.0, 2.0, size=int(n_samples)),
            "k": rng.uniform(0.25, 3.0, size=int(n_samples)),
        }

        symbols = [dTdx, dTdy, k]
        expr_v = _safe_numeric_expr(expr, symbols, vals)
        tgt_v = _safe_numeric_expr(target, symbols, vals)

        if not np.isfinite(expr_v).all() or not np.isfinite(tgt_v).all():
            return {
                "exact_recovery": False,
                "parse_ok": True,
                "symbolic_exact": False,
                "scale_estimate": float("nan"),
                "residual_rel": float("inf"),
            }

        denom = float(np.dot(tgt_v, tgt_v))
        if denom <= 1e-20:
            return {
                "exact_recovery": False,
                "parse_ok": True,
                "symbolic_exact": False,
                "scale_estimate": float("nan"),
                "residual_rel": float("inf"),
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
        }
    except Exception:
        return {
            "exact_recovery": False,
            "parse_ok": False,
            "symbolic_exact": False,
            "scale_estimate": float("nan"),
            "residual_rel": float("inf"),
        }


def expected_terms_from_equation(equation_str: str, n_features: int = 4) -> dict[str, Any]:
    feature_symbols = [sp.Symbol(f"x{i}") for i in range(int(n_features))]
    symbol_map = {str(s): s for s in feature_symbols}

    used = set()
    try:
        expr = parse_symbolic_expression(equation_str, symbol_map)
        free = expr.free_symbols
        for i, s in enumerate(feature_symbols):
            if s in free:
                used.add(i)
    except Exception:
        eq = _normalize_expr_string(str(equation_str))
        for i in range(int(n_features)):
            if re.search(rf"\bx{i}\b", eq):
                used.add(i)

    out = {f"uses_x{i}": (i in used) for i in range(int(n_features))}
    n_present = sum(int(v) for v in out.values())
    out["n_expected_terms_present"] = int(n_present)
    out["all_expected_terms_present"] = bool(n_present == int(n_features))
    return out