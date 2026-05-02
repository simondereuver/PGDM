from __future__ import annotations

from src.SR.common_utils.recovery_utils import (
    evaluate_heat_exact_recovery,
    expected_terms_from_equation,
)


def test_heat_recovery_correct_exact_target() -> None:
    qx = evaluate_heat_exact_recovery("-k*dTdx", component="qx")
    qy = evaluate_heat_exact_recovery("-k*dTdy", component="qy")
    assert qx["exact_recovery"] is True
    assert qy["exact_recovery"] is True


def test_heat_recovery_scaled_near_equivalent_target() -> None:
    qx = evaluate_heat_exact_recovery("-0.99*k*dTdx", component="qx", coeff_tol=0.05)
    assert qx["exact_recovery"] is True


def test_heat_recovery_reject_extra_additive_term() -> None:
    qx = evaluate_heat_exact_recovery("-k*dTdx + 5 + 5*dTdx", component="qx")
    assert qx["exact_recovery"] is False


def test_heat_recovery_reject_wrong_variable_dependency() -> None:
    qx = evaluate_heat_exact_recovery("-k*dTdy", component="qx")
    assert qx["exact_recovery"] is False


def test_heat_recovery_cross_component_mistake() -> None:
    qy = evaluate_heat_exact_recovery("-k*dTdx", component="qy")
    assert qy["exact_recovery"] is False


def test_ns_expected_terms_no_substring_overcredit() -> None:
    out = expected_terms_from_equation("add(x10, x11)", n_features=4)
    assert out["n_expected_terms_present"] == 0
    assert out["all_expected_terms_present"] is False


def test_ns_expected_terms_counts_actual_features() -> None:
    out = expected_terms_from_equation("add(add(x0, x2), x3)", n_features=4)
    assert out["uses_x0"] is True
    assert out["uses_x1"] is False
    assert out["uses_x2"] is True
    assert out["uses_x3"] is True
    assert out["n_expected_terms_present"] == 3
    assert out["all_expected_terms_present"] is False
