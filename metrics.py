from statistics import fmean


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
        return self.get_average_energy()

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
        return mean_abs_m / (self.size_m * self.size_n)
