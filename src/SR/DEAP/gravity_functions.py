from __future__ import annotations

import operator
import random

import numpy as np
from deap import algorithms, base, creator, gp, tools


def _safe_div(x, y):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    out = np.zeros_like(x, dtype=np.float32)
    mask = np.abs(y) > 1e-12
    out[mask] = x[mask] / y[mask]
    return out


def _safe_neg(x):
    return -np.asarray(x, dtype=np.float32)


def _ensure_deap_creator():
    if not hasattr(creator, "FitnessMinGravitySR"):
        creator.create("FitnessMinGravitySR", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualGravitySR"):
        creator.create("IndividualGravitySR", gp.PrimitiveTree, fitness=creator.FitnessMinGravitySR)


def _make_pset():
    pset = gp.PrimitiveSet("MAIN", 4)
    pset.renameArguments(ARG0="m1")
    pset.renameArguments(ARG1="m2")
    pset.renameArguments(ARG2="f3")
    pset.renameArguments(ARG3="f4")

    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(_safe_div, 2)
    pset.addPrimitive(_safe_neg, 1)
    return pset


def _pretty_expr(expr: str, variable_names: list[str]) -> str:
    expr = str(expr)
    for i, name in enumerate(variable_names):
        expr = expr.replace(f"ARG{i}", name)
    expr = expr.replace("inv_r1", "(1/r1)")
    expr = expr.replace("inv_r2", "(1/r2)")
    return expr


def _fit_one_deap_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    random_state: int = 0,
    population_size: int = 1200,
    generations: int = 30,
    cxpb: float = 0.5,
    mutpb: float = 0.3,
    tournament_size: int = 5,
    height_limit: int = 8,
):
    _ensure_deap_creator()
    pset = _make_pset()

    np.random.seed(int(random_state))
    random.seed(int(random_state))

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.IndividualGravitySR, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    def eval_individual(individual):
        fn = toolbox.compile(expr=individual)
        try:
            pred = fn(X_train[:, 0], X_train[:, 1], X_train[:, 2], X_train[:, 3])
            if np.isscalar(pred):
                pred = np.full_like(y_train, float(pred), dtype=np.float32)
            else:
                pred = np.asarray(pred, dtype=np.float32).reshape(-1)

            if pred.shape != y_train.shape:
                return (1e12,)
            if not np.isfinite(pred).all():
                return (1e12,)

            mse = float(np.mean((pred - y_train) ** 2))
            penalty = 1e-6 * len(individual)
            return (mse + penalty,)
        except Exception:
            return (1e12,)

    toolbox.register("evaluate", eval_individual)
    toolbox.register("select", tools.selTournament, tournsize=tournament_size)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=height_limit))
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=height_limit))

    pop = toolbox.population(n=int(population_size))
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("mean", np.mean)

    algorithms.eaSimple(
        population=pop,
        toolbox=toolbox,
        cxpb=float(cxpb),
        mutpb=float(mutpb),
        ngen=int(generations),
        stats=stats,
        halloffame=hof,
        verbose=False,
    )

    best = hof[0]
    best_fn = toolbox.compile(expr=best)
    return best, best_fn


def fit_deap_from_rows(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    variable_names: list[str],
    population_size: int = 1200,
    generations: int = 30,
) -> dict:
    best, fn = _fit_one_deap_gp(
        X_train=X_train,
        y_train=y_train,
        random_state=0,
        population_size=int(population_size),
        generations=int(generations),
    )

    y_pred = fn(X_eval[:, 0], X_eval[:, 1], X_eval[:, 2], X_eval[:, 3])
    if np.isscalar(y_pred):
        y_pred = np.full_like(y_eval, float(y_pred), dtype=np.float32)
    else:
        y_pred = np.asarray(y_pred, dtype=np.float32).reshape(-1)

    mse = float(np.mean((y_pred - y_eval) ** 2))
    mae = float(np.mean(np.abs(y_pred - y_eval)))

    return {
        "expression": _pretty_expr(best, variable_names),
        "mse": mse,
        "mae": mae,
        "n_train": int(len(y_train)),
        "n_eval": int(len(y_eval)),
        "model": best,
    }