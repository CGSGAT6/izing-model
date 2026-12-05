from statistics import fmean

import numpy as np


def autocorrelation(values, max_lag):
    """Нормированная автоковариация для лагов 0..max_lag."""
    series = np.asarray(values, dtype=float)
    if type(max_lag) is not int or not 0 <= max_lag < len(series):
        raise ValueError("max_lag должен быть целым числом от 0 до числа замеров минус 1")
    centered = series - series.mean()
    variance = np.mean(centered ** 2)
    if variance == 0:
        return [float("nan")] * (max_lag + 1)

    rho = [1.0]
    for lag in range(1, max_lag + 1):
        covariance = np.mean(centered[:-lag] * centered[lag:])
        rho.append(float(covariance / variance))
    return rho


def indexed_curve(values, xlabel, ylabel):
    """Кривая, у которой аргумент равен индексу точки (лаг или расстояние)."""
    return {
        "x": list(range(len(values))),
        "y": np.asarray(values).tolist(),
        "xlabel": xlabel,
        "ylabel": ylabel,
    }


class base_calculator:
    name = "Base"

    def __init__(self, name):
        self.name = name

    def init_lattice(self, m, n, lattice):
        self.lattice = lattice
        self.size_n = n
        self.size_m = m
        self.steps = []       
    def record_step(self, step):
        self.steps.append(step)
    def get_result(self):
        return self.steps    

class energy_calculator(base_calculator):
    name = "Energy"
    def __init__(self):
        self.E = 0

    def init_lattice(self, m, n, lattice):
        super().init_lattice(m, n, lattice)
        self.recalculate_energy()

    def recalculate_energy(self):
        E = 0
        for i in range(self.size_m):
            for j in range(self.size_n):
                s = self.lattice[i][j]
                right = self.lattice[i][(j + 1) % self.size_n]
                down = self.lattice[(i + 1) % self.size_m][j]
                E -= s * (right + down)
        self.E = E
    def record_step(self, step):
        self.recalculate_energy()
        self.steps.append([step, self.E])

    def get_map(self, func):
        return list(map(lambda elem: func(elem[1]), self.steps))

    def get_average_energy(self):
        if not self.steps:
            raise ValueError("Для средней энергии нужен хотя бы один замер")
        total = sum(energy for step, energy in self.steps)
        return total / (len(self.steps) * self.size_m * self.size_n)

    def get_results(self):
        return {"scalars": {self.name: self.get_average_energy()}, "curves": {}}

class magneto_calculator(base_calculator):
    name = "Magneto"
    def __init__(self):
        self.M = 0

    def init_lattice(self, m, n, lattice):
        super().init_lattice(m, n, lattice)
        self.recalculate_magneto()

    def recalculate_magneto(self):
        self.M = 0
        for i in range(self.size_m):
            self.M += sum(self.lattice[i])
        
    def record_step(self, step):
        self.recalculate_magneto()
        self.steps.append([step, self.M])

    def get_map(self, func):
        return list(map(lambda elem: func(elem[1]), self.steps))

    def get_average_magneto(self):
        if not self.steps:
            raise ValueError("Для средней магниты нужен хотя бы один замер")
        total = sum(magneto for step, magneto in self.steps)
        return total / (len(self.steps) * self.size_m * self.size_n)

    def get_results(self):
        mean_abs_m = fmean(abs(magneto) for _, magneto in self.steps)
        value = mean_abs_m / (self.size_m * self.size_n)
        return {"scalars": {self.name: value}, "curves": {}}


class autocorrelation_calculator:
    """Читает ряд source. Задай record_source=True, если запись поручена этому коррелятору."""

    def __init__(self, source, max_lag, transform=None, name=None, *, record_source=False):
        self.source = source
        self.max_lag = max_lag
        self.transform = transform
        self.name = name or f"{source.name}ACF"
        if record_source:
            self.init_lattice = source.init_lattice
            self.record_step = source.record_step

    def validate(self, n_meas):
        if type(self.max_lag) is not int or not 0 <= self.max_lag < n_meas:
            raise ValueError("Нужно целое 0 ≤ max_lag < n_meas")

    def init_lattice(self, m, n, lattice):
        pass

    def record_step(self, step):
        pass

    def get_results(self):
        values = [value for _, value in self.source.steps]
        if self.transform is not None:
            values = [self.transform(value) for value in values]
        rho = autocorrelation(values, self.max_lag)
        curve = indexed_curve(rho, "Лаг k, проходы Метрополиса", "Автокорреляция")
        return {"scalars": {}, "curves": {self.name: curve}}


class space_correlation_calculator(base_calculator):
    """Корреляции вдоль двух осей однородной периодической решётки."""

    def __init__(self, name="Spatial"):
        super().__init__(name)

    def init_lattice(self, m, n, lattice):
        super().init_lattice(m, n, lattice)
        self.gx = np.zeros(n // 2 + 1)
        self.gy = np.zeros(m // 2 + 1)
        self.sum_m = 0.0
        self.count = 0

    def record_step(self, step):
        spins = np.asarray(self.lattice)
        for r in range(len(self.gx)):
            self.gx[r] += np.mean(spins * np.roll(spins, -r, axis=1))
        for r in range(len(self.gy)):
            self.gy[r] += np.mean(spins * np.roll(spins, -r, axis=0))
        self.sum_m += spins.mean()
        self.count += 1

    def get_results(self):
        if self.count == 0:
            raise ValueError("Для пространственной корреляции нужен хотя бы один замер")
        gx = self.gx / self.count
        gy = self.gy / self.count
        mean_m = self.sum_m / self.count
        values = {"Gx": gx, "Gy": gy, "Cx": gx - mean_m**2, "Cy": gy - mean_m**2}
        curves = {
            name: indexed_curve(series, "Расстояние r", f"{name}(r)")
            for name, series in values.items()
        }
        return {"scalars": {}, "curves": curves}


# Сохраняем исходное написание для существующих импортов.
space_corellation_calculator = space_correlation_calculator
