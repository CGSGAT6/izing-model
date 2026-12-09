from collections import defaultdict, deque
from statistics import fmean

import numpy as np
from metrics import autocorrelation, indexed_curve


class base_calculator:
    def init_model(self, model):
        self.model = model
        self.steps = []


class energy_calculator(base_calculator):
    name = "Energy"

    def record_step(self, step):
        self.steps.append((step, self.model.energy()))

    def get_results(self):
        value = fmean(e for _, e in self.steps) / self.model.lattice.size
        return {"scalars": {self.name: value}, "curves": {}}


class magneto_calculator(base_calculator):
    name = "Magneto"

    def record_step(self, step):
        self.steps.append((step, self.model.magnetization()))

    def get_results(self):
        value = fmean(abs(m) for _, m in self.steps) / self.model.lattice.size
        return {"scalars": {self.name: value}, "curves": {}}


class autocorrelation_calculator(base_calculator):
    def __init__(self, source, max_lag, transform=None, name=None, *, record_source=False):
        self.source = source
        self.max_lag = max_lag
        self.transform = transform
        self.name = name or f"{source.name}ACF"
        self.record_source = record_source

    def validate(self, n_meas):
        if type(self.max_lag) is not int or not 0 <= self.max_lag < n_meas:
            raise ValueError("Expected 0 <= max_lag < n_meas")

    def init_model(self, model):
        if self.record_source:
            self.source.init_model(model)

    def record_step(self, step):
        if self.record_source:
            self.source.record_step(step)

    def get_results(self):
        values = [v for _, v in self.source.steps]
        if self.transform is not None:
            values = list(map(self.transform, values))
        curve = indexed_curve(autocorrelation(values, self.max_lag), "Лаг, проходы", self.name)
        return {"scalars": {}, "curves": {self.name: curve}}


def graph_distance_pairs(lattice, max_distance=None):
    """Unordered pairs grouped by shortest path. Skip unreachable vertices."""
    if max_distance is not None and max_distance < 0:
        raise ValueError("Expected nonnegative max_distance")
    pairs = defaultdict(list)
    for start in range(lattice.size):
        queue = deque([(start, 0)])
        seen = {start}
        while queue:
            i, r = queue.popleft()
            if i >= start:
                pairs[r].append((start, i))
            if r == max_distance:
                continue
            for j in lattice.neighbors[i]:
                if j not in seen:
                    seen.add(j)
                    queue.append((j, r + 1))
    return dict(pairs)


def axis_pairs(lattice, axis):
    if lattice.shape is None or axis not in ("x", "y"):
        raise ValueError("Axis correlations require a rectangular lattice and x or y")
    m, n = lattice.shape
    grid = np.arange(m * n).reshape(m, n)
    if axis == "y":
        grid = grid.T
    periodic = lattice.boundary == "periodic"
    length = grid.shape[1]
    pairs = {}
    for r in range(length // 2 + 1 if periodic else length):
        shifted = np.roll(grid, -r, axis=1)
        end = length if periodic else length - r
        pairs[r] = np.column_stack((grid[:, :end].ravel(), shifted[:, :end].ravel()))
    return pairs


class spatial_correlation_calculator(base_calculator):
    """Average products over time and pairs. Subtract local means for connected C."""

    def __init__(self, pair_selector=graph_distance_pairs, name="G", connected_name=None):
        self.select = pair_selector
        self.name = name
        self.connected_name = connected_name or ("C" + name[1:] if name.startswith("G") else name + "Connected")
        if self.name == self.connected_name:
            raise ValueError("Curve names must differ")

    def init_model(self, model):
        self.model = model
        n = model.lattice.size
        self.groups = {}
        for r, pairs in sorted(self.select(model.lattice).items()):
            a = np.asarray(pairs)
            if (a.ndim != 2 or a.shape[1] != 2 or not a.size or a.dtype.kind not in "iu"
                    or a.min() < 0 or a.max() >= n):
                raise ValueError(f"Invalid vertex pairs at distance {r}")
            self.groups[r] = a.T
        if not self.groups:
            raise ValueError("No pairs selected")
        self.total = np.zeros(len(self.groups))
        self.spin_sum = np.zeros(n)
        self.count = 0

    def record_step(self, step):
        spins = np.asarray(self.model.spins)
        self.spin_sum += spins
        for k, (i, j) in enumerate(self.groups.values()):
            self.total[k] += np.mean(spins[i] * spins[j])
        self.count += 1

    def get_results(self):
        if not self.count:
            raise ValueError("No observations")
        means = self.spin_sum / self.count
        g = self.total / self.count
        c = g - [np.mean(means[i] * means[j]) for i, j in self.groups.values()]
        curves = {}
        for name, values in ((self.name, g), (self.connected_name, c)):
            curves[name] = dict(x=list(self.groups), y=values.tolist(), xlabel="Расстояние r", ylabel=name)
        return {"scalars": {}, "curves": curves}


def binder_from_moments(m2, m4):
    """Works on scalars and arrays. Zero second moment means undefined U4."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = 1 - np.asarray(m4) / (3 * np.asarray(m2, dtype=float)**2)
    return np.where(np.asarray(m2) == 0, np.nan, result)[()]


class binder_calculator(base_calculator):
    """Moments of m=M/N. Average moments over disorder before taking the ratio."""
    name = "Binder"

    def init_model(self, model):
        self.model = model
        self.count = 0
        self.m2 = self.m4 = 0.0

    def record_step(self, step):
        m2 = (self.model.magnetization() / self.model.lattice.size)**2
        self.m2 += m2
        self.m4 += m2**2
        self.count += 1

    def get_results(self):
        if not self.count:
            raise ValueError("No observations")
        a, b = self.m2 / self.count, self.m4 / self.count
        return {"scalars": {"M2": a, "M4": b, self.name: float(binder_from_moments(a, b))},
                "curves": {}}
