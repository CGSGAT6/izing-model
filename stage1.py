import random
import math
import matplotlib.pyplot as plt

N = 100          # число спинов в цепочке
n_therm = 1000   # проходов разогрева
n_meas = 10000   # проходов, по которым усредняем

# энергия цепочки, замкнутой в кольцо
def energy(spins):
    E = 0
    for i in range(len(spins)):
        E = E - spins[i] * spins[(i + 1) % len(spins)]
    return E

# один проход алгоритма Метрополиса
def sweep(spins, T):
    size = len(spins)
    for k in range(size):
        i = random.randrange(size)
        left = spins[i - 1]
        right = spins[(i + 1) % size]

        dE = 2 * spins[i] * (left + right)

        if dE <= 0 or random.random() < math.exp(-dE / T):
            spins[i] = -spins[i]

# возвращает энергию и теплоёмкость на один спин
def run(T):
    spins = [random.choice([-1, 1]) for i in range(N)]

    # даём системе прийти в равновесие
    for step in range(n_therm):
        sweep(spins, T)

    sum_E = 0
    sum_E2 = 0
    for step in range(n_meas):
        sweep(spins, T)
        E = energy(spins)
        sum_E = sum_E + E
        sum_E2 = sum_E2 + E * E

    mean_E = sum_E / n_meas
    mean_E2 = sum_E2 / n_meas
    e = mean_E / N
    c = (mean_E2 - mean_E ** 2) / (N * T ** 2)
    return e, c

# решение для длинной цепочки
def e_exact(T):
    return -math.tanh(1 / T)

def c_exact(T):
    return (1 / T) ** 2 / math.cosh(1 / T) ** 2

# расчёт для набора температур
if __name__ == "__main__":
    random.seed(67)
    temps = [0.6 + 0.2 * k for k in range(18)]      # 0.6, 0.8, ..., 4.0
    e_mc = []
    c_mc = []
    for T in temps:
        e, c = run(T)
        e_mc.append(e)
        c_mc.append(c)
        print(f"T = {T:.1f}   e = {e:.4f} (точно {e_exact(T):.4f})   "
              f"c = {c:.4f} (точно {c_exact(T):.4f})")

    # графики
    T_fine = [0.5 + 0.02 * k for k in range(176)]

    plt.figure(figsize=(11, 4))

    plt.subplot(1, 2, 1)
    plt.plot(temps, e_mc, "o", label="Монте-Карло")
    plt.plot(T_fine, [e_exact(T) for T in T_fine], "-", label="точное решение")
    plt.xlabel("T")
    plt.ylabel("энергия на спин e")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(temps, c_mc, "o", label="Монте-Карло")
    plt.plot(T_fine, [c_exact(T) for T in T_fine], "-", label="точное решение")
    plt.xlabel("T")
    plt.ylabel("теплоёмкость на спин c")
    plt.legend()

    plt.tight_layout()
    plt.savefig("ising_simple.png", dpi=150)
    plt.show()
