import random
import math
import matplotlib.pyplot as plt

random.seed(67)

# Инициализация решётки размером m строк на n столбцов
def init_lattice(m, n, mode="random"):
    if mode == "up":
        return [[1 for _ in range(n)] for _ in range(m)]
    return [[random.choice([-1, 1]) for _ in range(n)] for _ in range(m)]

# Полная энергия и намагниченность
def calc_observables(spins, m, n):
    E = 0
    M = 0
    for i in range(m):
        for j in range(n):
            s = spins[i][j]
            M += s
            right = spins[i][(j + 1) % n]
            down = spins[(i + 1) % m][j]
            E -= s * (right + down)
    return E, M

# Один проход Метрополиса m * n попыток переворота
def sweep(spins, m, n, exp_table):
    N = m * n
    for _ in range(N):
        i = random.randrange(m)
        j = random.randrange(n)
        s = spins[i][j]

        neighbors = (
                spins[(i - 1) % m][j] +
                spins[(i + 1) % m][j] +
                spins[i][(j - 1) % n] +
                spins[i][(j + 1) % n]
        )
        dE = 2 * s * neighbors

        if dE <= 0 or random.random() < exp_table[dE]:
            spins[i][j] = -s

# Основной запуск для заданных размеров (m, n) и температуры T
def run(m, n, T, n_therm=1000, n_meas=5000):
    N = m * n
    spins = init_lattice(m, n, mode="random")

    exp_table = {4: math.exp(-4.0 / T), 8: math.exp(-8.0 / T)}

    # 1. разогрев
    for _ in range(n_therm):
        sweep(spins, m, n, exp_table)

    # 2. Измерения
    E_series = []
    M_series = []
    for _ in range(n_meas):
        sweep(spins, m, n, exp_table)
        E, M = calc_observables(spins, m, n)
        E_series.append(E)
        M_series.append(M)

    # 3. Расчёт средних и флуктуаций
    mean_E = sum(E_series) / n_meas
    mean_E2 = sum(x * x for x in E_series) / n_meas

    # берём модуль намагниченности M
    abs_M = [abs(x) for x in M_series]
    mean_M = sum(abs_M) / n_meas
    mean_M2 = sum(x * x for x in M_series) / n_meas

    e = mean_E / N
    mag = mean_M / N
    c = (mean_E2 - mean_E ** 2) / (N * T ** 2)
    chi = (mean_M2 - mean_M ** 2) / (N * T)

    return {
        "e": e,
        "mag": mag,
        "c": c,
        "chi": chi,
        "E_series": E_series,
        "M_series": M_series
    }

# для сбора произвольных метрик

# Основной запуск для заданных размеров (m, n) и температуры T
DEFAULT_N_THERM = 1000
DEFAULT_N_MEAS = 5000


def run_metrics(config, metr):
    n_therm = config.get("n_therm", DEFAULT_N_THERM)
    n_meas = config.get("n_meas", DEFAULT_N_MEAS)
    
    n = config["n"]
    m = config["m"]
    T = config["T"]
    spins = init_lattice(m, n, mode="random")
    metr.init_lattice(spins, m, n)

    exp_table = {4: math.exp(-4.0 / T), 8: math.exp(-8.0 / T)}

    # 1. разогрев
    for _ in range(n_therm):
        sweep(spins, m, n, exp_table)

    # 2. Измерения

    for step in range(n_meas):
        sweep(spins, m, n, exp_table)
        metr.record_step(step)

    return metr.get_stage_results()


# квадратная решетка m = n
if __name__ == "__main__":
    m = n = 16
    temps = [1.5, 1.8, 2.0, 2.1, 2.2, 2.27, 2.35, 2.5, 2.8, 3.2, 3.6]

    e_list, mag_list, c_list, chi_list = [], [], [], []

    print(f"Моделирование решётки {m}x{n} (N = {m * n}):")
    for T in temps:
        res = run(m, n, T, n_therm=1500, n_meas=4000)
        e_list.append(res["e"])
        mag_list.append(res["mag"])
        c_list.append(res["c"])
        chi_list.append(res["chi"])
        print(
            f"T = {T:.2f} | e = {res['e']:.4f} | |m| = {res['mag']:.4f} | c = {res['c']:.4f} | chi = {res['chi']:.4f}")

    # Графики
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))

    axs[0, 0].plot(temps, e_list, "o-", color="tab:blue")
    axs[0, 0].axvline(2.269, color="gray", linestyle="--", label="Tc ≈ 2.269")
    axs[0, 0].set_xlabel("T")
    axs[0, 0].set_ylabel("Энергия на спин e")
    axs[0, 0].legend()

    axs[0, 1].plot(temps, mag_list, "o-", color="tab:green")
    axs[0, 1].axvline(2.269, color="gray", linestyle="--", label="Tc ≈ 2.269")
    axs[0, 1].set_xlabel("T")
    axs[0, 1].set_ylabel("Намагниченность |m|")
    axs[0, 1].legend()

    axs[1, 0].plot(temps, c_list, "o-", color="tab:red")
    axs[1, 0].axvline(2.269, color="gray", linestyle="--", label="Tc ≈ 2.269")
    axs[1, 0].set_xlabel("T")
    axs[1, 0].set_ylabel("Теплоёмкость c")
    axs[1, 0].legend()

    axs[1, 1].plot(temps, chi_list, "o-", color="tab:purple")
    axs[1, 1].axvline(2.269, color="gray", linestyle="--", label="Tc ≈ 2.269")
    axs[1, 1].set_xlabel("T")
    axs[1, 1].set_ylabel("Восприимчивость χ")
    axs[1, 1].legend()

    plt.tight_layout()
    plt.savefig("ising_2d_main.png", dpi=150)
    plt.show()