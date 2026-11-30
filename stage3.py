import random
import math
import metricizer as metr_module
from metricizer import metricizer
from metrics import base_calculator, magneto_calculator

random.seed(67)

# 6 направлений соседей на плоской треугольной сетке
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]

def build_hex_schemes(scheme="with_center", radius=1):
    """
    scheme == "with_center":
        Верхняя схема: правильный шестиугольник, разбитый на 6 треугольников
        (есть центральный узел (0, 0) с 6 соседями; при radius=1 всего 7 узлов и 12 рёбер).
    scheme == "without_center":
        Нижняя схема: просто шестиугольник без центрального узла и радиальных связей
        (при radius=1 это кольцо из 6 узлов и 6 рёбер; при radius > 1 — сотовая решётка без центров).
    """
    nodes = set()
    for q in range(-radius, radius + 1):
        for r in range(-radius, radius + 1):
            if abs(q + r) <= radius:
                # В схеме без центра убираем узлы треугольной подрешётки с (q - r) % 3 == 0
                # При radius=1 это убирает ровно центральный узел (0, 0), оставляя 6 вершин шестиугольника!
                if scheme == "without_center" and (q - r) % 3 == 0:
                    continue
                nodes.add((q, r))

    node_list = sorted(nodes)
    idx_map = {coord: idx for idx, coord in enumerate(node_list)}
    center_idx = idx_map.get((0, 0), None)  # индекс центрального спина (только в схеме с центром)

    adj = []
    edges = []
    for idx, (q, r) in enumerate(node_list):
        nbrs = []
        for dq, dr in DIRS:
            nb = (q + dq, r + dr)
            if nb in idx_map:
                nb_idx = idx_map[nb]
                nbrs.append(nb_idx)
                if idx < nb_idx:
                    edges.append((idx, nb_idx))
        adj.append(nbrs)

    return adj, edges, center_idx

# 1. Калькулятор удельной энергии для плоской схемы
class hex_energy_calculator(base_calculator):
    name = "Energy"

    def __init__(self):
        self.E = 0
        self.edges = []

    def init_lattice(self, m, n, lattice):
        super().init_lattice(1, len(lattice), lattice)
        self.recalculate_energy()

    def recalculate_energy(self):
        spins = self.lattice
        self.E = -sum(spins[u] * spins[v] for u, v in self.edges)

    def record_step(self, step):
        self.recalculate_energy()
        self.steps.append([step, self.E])

    def get_results(self):
        total = sum(energy for _, energy in self.steps)
        return total / (len(self.steps) * self.size_n)

# 2. Калькулятор средней намагниченности |m|
class hex_magneto_calculator(magneto_calculator):
    def init_lattice(self, m, n, lattice):
        base_calculator.init_lattice(self, 1, len(lattice), lattice)
        self.recalculate_magneto()

    def recalculate_magneto(self):
        self.M = sum(self.lattice)

# 3. Специальный калькулятор для состояния в центре
class center_correlation_calculator(base_calculator):
    name = "CenterCorr"

    def __init__(self):
        self.center_idx = None

    def init_lattice(self, m, n, lattice):
        super().init_lattice(1, len(lattice), lattice)

    def record_step(self, step):
        if self.center_idx is None:
            # В схеме без центра считаем корреляцию противоположных вершин шестиугольника
            corr = self.lattice[0] * self.lattice[-1]
        else:
            # В схеме с центром считаем среднее произведение s_центр * s_край
            s_c = self.lattice[self.center_idx]
            others = [s for idx, s in enumerate(self.lattice) if idx != self.center_idx]
            corr = sum(s_c * s for s in others) / len(others)
        self.steps.append([step, corr])

    def get_results(self):
        return sum(val for _, val in self.steps) / len(self.steps)

# Алгоритм Метрополиса по узлам выбранной схемы
def sweep_hex(spins, adj, exp_table):
    N = len(spins)
    for _ in range(N):
        i = random.randrange(N)
        s = spins[i]
        nbr_sum = sum(spins[nb] for nb in adj[i])
        dE = 2 * s * nbr_sum
        if dE <= 0 or random.random() < exp_table[dE]:
            spins[i] = -s

def run_metrics_hex(config, metr):
    n_therm = config.get("n_therm", 1500)
    n_meas = config.get("n_meas", 5000)
    scheme = config.get("scheme", "with_center")
    radius = config.get("radius", 1)
    T = config["T"]

    adj, edges, center_idx = build_hex_schemes(scheme=scheme, radius=radius)
    N = len(adj)
    spins = [random.choice([-1, 1]) for _ in range(N)]

    for calc in metr.calculator_instance_list:
        if hasattr(calc, "edges"):
            calc.edges = edges
        if hasattr(calc, "center_idx"):
            calc.center_idx = center_idx

    metr.init_lattice(spins, 1, N)
    exp_table = {dE: math.exp(-float(dE) / T) for dE in (2, 4, 6, 8, 10, 12)}

    for _ in range(n_therm):
        sweep_hex(spins, adj, exp_table)

    for step in range(n_meas):
        sweep_hex(spins, adj, exp_table)
        metr.record_step(step)

    return metr.get_stage_results()

metr_module.run_metrics = run_metrics_hex

if __name__ == "__main__":
    config = {
        "stage3_lattices": {
            "variables": ["scheme", "T"],
            "scheme": ["without_center", "with_center"],
            "T": [0.5, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 3.6, 4.2],
            "radius": 1,   # radius=1 даёт ровно 6 узлов (без центра) и 7 узлов (6 треугольников с центром)
            "n_therm": 1500,
            "n_meas": 5000
        }
    }

    m = metricizer([hex_energy_calculator, hex_magneto_calculator, center_correlation_calculator], config)
    m.run_table()
    m.show("stage3_lattices", x="T")