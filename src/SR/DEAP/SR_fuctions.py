import numpy as np
import operator
import random
from deap import base, creator, tools, gp, algorithms
def learn_energy_balance_gp(
    qx,
    qy,
    dTdt,
    source,
    dx,
    pop_size=400,
    ngen=50,
):
    """
    Discovers the PDE:
        div(q) = -rho*c*dTdt + source

    via symbolic regression using DEAP.

    Parameters
    ----------
    qx, qy : ndarray (H, W)
        Heat flux components
    dTdt : ndarray (H, W)
        Time derivative of temperature
    source : ndarray (H, W)
        Source term s(x,t)
    dx : float
        Spatial grid spacing
    """

    # -----------------------------------
    # Compute divergence of q
    # -----------------------------------
    div_q = (
        np.gradient(qx, dx, axis=1) +
        np.gradient(qy, dx, axis=0)
    )

    # Flatten data
    div_q_f = div_q.ravel()
    dTdt_f = dTdt.ravel()
    s_f = source.ravel()

    X = np.column_stack([div_q_f, dTdt_f, s_f])

    # -----------------------------------
    # GP setup
    # -----------------------------------
    pset = gp.PrimitiveSet("MAIN", 3)
    pset.renameArguments(ARG0="div_q")
    pset.renameArguments(ARG1="dTdt")
    pset.renameArguments(ARG2="s")

    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(operator.neg, 1)

    pset.addEphemeralConstant("c", lambda: random.uniform(-5, 5))

    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    # -----------------------------------
    # Fitness: residual should be zero
    # -----------------------------------
    def eval_pde(individual):
        func = toolbox.compile(expr=individual)
        residual = np.array([func(*row) for row in X])

        mse = np.mean(residual**2)
        size_penalty = 0.01 * len(individual)

        return (mse + size_penalty,)

    toolbox.register("evaluate", eval_pde)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

    toolbox.decorate("mate", gp.staticLimit(operator.attrgetter("height"), 6))
    toolbox.decorate("mutate", gp.staticLimit(operator.attrgetter("height"), 6))

    # -----------------------------------
    # Run GP
    # -----------------------------------
    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)

    algorithms.eaSimple(
        pop, toolbox,
        cxpb=0.5,
        mutpb=0.2,
        ngen=ngen,
        halloffame=hof,
        verbose=True
    )

    best_eq = hof[0]
    return best_eq
def deap_learn_heat_flux_gp(T, k, qx, qy, dx=1.0):
    """
    Learns symbolic expressions for qx and qy using GP,
    explicitly including k so GP can discover q = -k * grad(T).

    Inputs to GP:
        k, T, dTdx, dTdy
    """
    # -------------------------------------------------
    # 1. Compute gradients
    # -------------------------------------------------
    dTdy, dTdx = np.gradient(T, dx, dx, edge_order=2)

    # -------------------------------------------------
    # 2. Flatten data for GP
    # -------------------------------------------------
    dTdx_f = dTdx.ravel()
    dTdy_f = dTdy.ravel()
    k_f = k.ravel()
    qx_f = qx.ravel()
    qy_f = qy.ravel()

    # Feature matrix
    # X0 = dTdx, X1 = dTdy, X2 = k
    X = np.column_stack([dTdx_f, dTdy_f, k_f])

    # Optional: remove degenerate points
    mask = np.isfinite(X).all(axis=1)

    X = X[mask]
    qx_f = qx_f[mask]
    qy_f = qy_f[mask]
    # -------------------------------------------------
    # 3. Primitive set
    # -------------------------------------------------
    pset = gp.PrimitiveSet("MAIN", arity=3)
    pset.renameArguments(ARG0="dTdx", ARG1="dTdy", ARG2="k")

    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)

    def protected_div(a, b):
        return a / b if abs(b) > 1e-12 else 0.0

    pset.addPrimitive(protected_div, 2)
    pset.addPrimitive(operator.neg, 1)

    pset.addEphemeralConstant("rand", lambda: random.uniform(-1.0, 1.0))

    # -------------------------------------------------
    # 4. Fitness + individual definitions
    # -------------------------------------------------
    if "FitnessMin" not in creator.__dict__:
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    if "Individual" not in creator.__dict__:
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()

    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("compile", gp.compile, pset=pset)

    # -------------------------------------------------
    # 5. Fitness function factory
    # -------------------------------------------------
    def make_fitness(y_true):
        def fitness(individual):
            func = toolbox.compile(expr=individual)
            try:
                y_pred = np.array([func(*x) for x in X])
                mse = np.mean((y_pred - y_true) ** 2)
            except Exception:
                return (1e12,)
            return (mse,)
        return fitness

    # -------------------------------------------------
    # 6. Train GP for qx
    # -------------------------------------------------
    toolbox.register("evaluate", make_fitness(qx_f))
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr, pset=pset)

    toolbox.decorate("mate", gp.staticLimit(key=len, max_value=17))
    toolbox.decorate("mutate", gp.staticLimit(key=len, max_value=17))

    pop = toolbox.population(3000)
    hof_qx = tools.HallOfFame(1)

    algorithms.eaSimple(
        pop,
        toolbox,
        cxpb=0.5,
        mutpb=0.3,
        ngen=30,
        halloffame=hof_qx,
        verbose=False
    )

    best_qx = hof_qx[0]
    func_qx = toolbox.compile(expr=best_qx)

    # -------------------------------------------------
    # 7. Train GP for qy
    # -------------------------------------------------
    toolbox.unregister("evaluate")
    toolbox.register("evaluate", make_fitness(qy_f))

    pop = toolbox.population(3000)
    hof_qy = tools.HallOfFame(1)

    algorithms.eaSimple(
        pop,
        toolbox,
        cxpb=0.5,
        mutpb=0.3,
        ngen=30,
        halloffame=hof_qy,
        verbose=False
    )

    best_qy = hof_qy[0]
    func_qy = toolbox.compile(expr=best_qy)

    # -------------------------------------------------
    # 8. Predictions
    # -------------------------------------------------
    qx_pred = np.array([func_qx(*x) for x in X])
    qy_pred = np.array([func_qy(*x) for x in X])

    q_mse = float(np.mean((qx_pred - qx_f)**2 + (qy_pred - qy_f)**2))
    return {
        "best_qx_tree": best_qx,
        "best_qy_tree": best_qy,
        "qx_expression": str(best_qx),
        "qy_expression": str(best_qy),
        "q_mse": q_mse,
    }
