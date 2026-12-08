import random
import math
from itertools import product
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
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


def opposite_pair(scheme="with_center", radius=1):
    """Индексы двух противоположных вершин шестиугольника (-radius, 0) и (radius, 0).
    Узлы нумеруются так же, как в build_hex_schemes (отсортированный список координат)."""
    nodes = sorted((q, r) for q in range(-radius, radius + 1) for r in range(-radius, radius + 1)
                   if abs(q + r) <= radius
                   and not (scheme == "without_center" and (q - r) % 3 == 0))
    return nodes.index((-radius, 0)), nodes.index((radius, 0))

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

# 4. Корреляция противоположных вершин — одна и та же величина для обеих схем
class opposite_correlation_calculator(base_calculator):
    name = "OppCorr"

    def __init__(self):
        self.opp_pair = None

    def init_lattice(self, m, n, lattice):
        super().init_lattice(1, len(lattice), lattice)

    def record_step(self, step):
        i, j = self.opp_pair
        self.steps.append([step, self.lattice[i] * self.lattice[j]])

    def get_results(self):
        return sum(val for _, val in self.steps) / len(self.steps)

# 5. Теплоёмкость на спин по флуктуациям энергии: c = (<E^2> - <E>^2) / (N T^2)
class hex_heat_calculator(hex_energy_calculator):
    name = "Heat"

    def __init__(self):
        super().__init__()
        self.temperature = None

    def get_results(self):
        energies = [energy for _, energy in self.steps]
        mean_E = sum(energies) / len(energies)
        mean_E2 = sum(e * e for e in energies) / len(energies)
        return (mean_E2 - mean_E ** 2) / (self.size_n * self.temperature ** 2)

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
        if hasattr(calc, "opp_pair"):
            calc.opp_pair = opposite_pair(scheme, radius)
        if hasattr(calc, "temperature"):
            calc.temperature = T

    metr.init_lattice(spins, 1, N)
    exp_table = {dE: math.exp(-float(dE) / T) for dE in (2, 4, 6, 8, 10, 12)}

    for _ in range(n_therm):
        sweep_hex(spins, adj, exp_table)

    for step in range(n_meas):
        sweep_hex(spins, adj, exp_table)
        metr.record_step(step)

    return metr.get_stage_results()

metr_module.run_metrics = run_metrics_hex

# Точное решение полным перебором: 2^6 = 64 и 2^7 = 128 конфигураций.
# Наблюдаемые определены так же, как в калькуляторах выше.
def exact_averages(scheme, T, radius=1):
    adj, edges, center_idx = build_hex_schemes(scheme=scheme, radius=radius)
    i_opp, j_opp = opposite_pair(scheme, radius)
    N = len(adj)
    Z = sum_E = sum_E2 = sum_absM = sum_corr = sum_opp = 0.0
    for spins in product((-1, 1), repeat=N):
        E = -sum(spins[u] * spins[v] for u, v in edges)
        w = math.exp(-E / T)
        if center_idx is None:
            corr = spins[0] * spins[-1]
        else:
            corr = sum(spins[center_idx] * s for idx, s in enumerate(spins)
                       if idx != center_idx) / (N - 1)
        Z += w
        sum_E += w * E
        sum_E2 += w * E * E
        sum_absM += w * abs(sum(spins))
        sum_corr += w * corr
        sum_opp += w * spins[i_opp] * spins[j_opp]
    mean_E, mean_E2 = sum_E / Z, sum_E2 / Z
    return {"Energy": mean_E / N,
            "Heat": (mean_E2 - mean_E ** 2) / (N * T ** 2),
            "Magneto": sum_absM / Z / N,
            "CenterCorr": sum_corr / Z,
            "OppCorr": sum_opp / Z}


def setup_axes(ax):
    """Основная и мелкая сетка, чтобы по графику можно было снять значения."""
    ax.minorticks_on()
    ax.grid(which="major", color="0.70", linewidth=0.8)
    ax.grid(which="minor", color="0.88", linewidth=0.5, linestyle=":")
    ax.set_axisbelow(True)
    ax.set_xlabel(r"Температура $T$, $J/k_\mathrm{B}$")
    ax.set_xlim(0.4, 4.3)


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

    m = metricizer([hex_energy_calculator, hex_heat_calculator, hex_magneto_calculator,
                    center_correlation_calculator, opposite_correlation_calculator], config)
    rows = m.run_table()["stage3_lattices"]

    # Графики. Единицы: J = 1, k_B = 1, магнитный момент спина mu = 1.
    T_fine = [0.4 + 0.01 * k for k in range(391)]      # 0.40 ... 4.30
    schemes = {
        "without_center": {"color": "tab:blue",
                           "name": "кольцо из 6 спинов",
                           "e0": -1.0, "e0_text": r"$e_0=-J$"},
        "with_center": {"color": "tab:orange",
                        "name": "6 треугольников с центром",
                        "e0": -12 / 7, "e0_text": r"$e_0=-12J/7\approx-1.714J$"},
    }
    mc = {}       # точки Монте-Карло: scheme -> (temps, rows)
    exact = {}    # точный перебор: scheme -> список словарей на сетке T_fine
    for scheme in schemes:
        pts = sorted((row["T"], row) for row in rows if row["scheme"] == scheme)
        mc[scheme] = ([T for T, _ in pts], [row for _, row in pts])
        exact[scheme] = [exact_averages(scheme, T) for T in T_fine]

    def plot_pair(ax, key, scheme, label, linestyle="-", marker="o"):
        """Линия — точный перебор, маркеры — Монте-Карло, один цвет на схему.
        В легенду попадает одна строка, где линия и маркер нарисованы вместе."""
        style = schemes[scheme]
        temps, mc_rows = mc[scheme]
        line, = ax.plot(T_fine, [d[key] for d in exact[scheme]], linestyle,
                        color=style["color"], linewidth=1.3)
        dots, = ax.plot(temps, [row[key] for row in mc_rows], marker, color=style["color"],
                        markeredgecolor="black", markeredgewidth=0.6, linestyle="none")
        ax.legend_items.append(((line, dots), label))

    def add_legend(ax, **kwargs):
        handles = [h for h, _ in ax.legend_items] + ax.get_legend_handles_labels()[0]
        labels = [l for _, l in ax.legend_items] + ax.get_legend_handles_labels()[1]
        ax.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None)},
                  title="линии — точный перебор, точки — Монте-Карло",
                  title_fontsize=8.5, fontsize=9, **kwargs)

    # ---------- Рисунок 1: энергия и теплоёмкость ----------
    fig1, (ax_e, ax_c) = plt.subplots(2, 1, figsize=(10, 9.5))
    ax_e.legend_items, ax_c.legend_items = [], []
    for scheme, style in schemes.items():
        plot_pair(ax_e, "Energy", scheme, style["name"])
        ax_e.axhline(style["e0"], color=style["color"], linestyle=":", linewidth=1.2,
                     label="основное состояние: " + style["e0_text"])
        plot_pair(ax_c, "Heat", scheme, style["name"])
        T_peak, peak = max(zip(T_fine, exact[scheme]), key=lambda x: x[1]["Heat"])
        ax_c.axvline(T_peak, color=style["color"], linestyle="--", linewidth=1,
                     label=f"максимум $c$: T ≈ {T_peak:.2f}")
    ax_e.set_ylabel(r"Энергия на спин $e=\langle E\rangle/N$, $J$")
    ax_e.set_title("а) Удельная энергия")
    ax_e.set_ylim(-1.85, 0)
    add_legend(ax_e, loc="lower right")
    ax_c.set_ylabel(r"Теплоёмкость на спин $c=(\langle E^2\rangle-\langle E\rangle^2)/(Nk_\mathrm{B}T^2)$, $k_\mathrm{B}$")
    ax_c.set_title("б) Удельная теплоёмкость")
    ax_c.set_ylim(0, 0.62)
    add_legend(ax_c, loc="upper right")
    for ax in (ax_e, ax_c):
        setup_axes(ax)
    fig1.tight_layout()
    fig1.savefig("ising_stage3_energy.png", dpi=200)

    # ---------- Рисунок 2: намагниченность и корреляции ----------
    fig2, (ax_m, ax_g) = plt.subplots(2, 1, figsize=(10, 9.5))
    ax_m.legend_items, ax_g.legend_items = [], []
    for scheme, style in schemes.items():
        plot_pair(ax_m, "Magneto", scheme, style["name"])
        plot_pair(ax_g, "OppCorr", scheme,
                  f"{style['name']}: противоположные вершины")
    # корреляция центр — вершина есть только у схемы с центром
    plot_pair(ax_g, "CenterCorr", "with_center",
              "с центром: центр — вершина",
              linestyle="--", marker="s")
    # При T -> бесконечности все 2^N конфигураций равновероятны: <|M|>/N = 0.3125 для N = 6 и N = 7.
    ax_m.axhline(0.3125, color="gray", linestyle="--", linewidth=1,
                 label=r"предел $T\to\infty$: $|m|=0.3125$ (для $N=6$ и $N=7$)")
    ax_g.axhline(0, color="gray", linestyle="--", linewidth=1,
                 label=r"предел $T\to\infty$: корреляция $\to 0$")
    ax_m.set_ylabel(r"Намагниченность на спин $|m|=\langle|M|\rangle/N$")
    ax_m.set_title("а) Средний модуль намагниченности")
    ax_m.set_ylim(0.25, 1.03)
    add_legend(ax_m, loc="upper right")
    ax_g.set_ylabel(r"Спин-спиновая корреляция $\langle s_i s_j\rangle$")
    ax_g.set_title("б) Корреляция спинов")
    ax_g.set_ylim(-0.05, 1.05)
    add_legend(ax_g, loc="upper right")
    for ax in (ax_m, ax_g):
        setup_axes(ax)
    fig2.tight_layout()
    fig2.savefig("ising_stage3_order.png", dpi=200)

    plt.show()
