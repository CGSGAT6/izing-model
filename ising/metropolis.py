from math import exp, isfinite


def sweep(model, T):
    """N random single-spin proposals with replacement, k_B = 1."""
    if not isfinite(T) or T <= 0:
        raise ValueError("Expected finite T > 0")
    n = model.lattice.size
    for _ in range(n):
        i = model.rng.randrange(n)
        delta = model.delta_energy(i)
        if delta <= 0 or model.rng.random() < exp(-delta / T):
            model.spins[i] *= -1


def simulate(model, T, n_therm, n_meas, calculators):
    if n_therm < 0 or n_meas < 1:
        raise ValueError("Expected n_therm >= 0 and n_meas >= 1")
    for calc in calculators:
        if hasattr(calc, "validate"):
            calc.validate(n_meas)
        calc.init_model(model)
    for _ in range(n_therm):
        sweep(model, T)
    for step in range(n_meas):
        sweep(model, T)
        for calc in calculators:
            calc.record_step(step)
