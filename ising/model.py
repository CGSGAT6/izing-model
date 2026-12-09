import random
from math import isfinite


class IsingModel:
    """H = -sum(J_ij s_i s_j). J may be one value per edge."""

    def __init__(self, lattice, J=1, *, spins=None, rng=None):
        self.lattice = lattice
        self.rng = rng if rng is not None else random.Random()
        self.spins = (list(spins) if spins is not None else
                      [self.rng.choice((-1, 1)) for _ in range(lattice.size)])
        if len(self.spins) != lattice.size or any(s not in (-1, 1) for s in self.spins):
            raise ValueError("Expected one spin (+1 or -1) per vertex")
        self.spins = list(map(int, self.spins))
        self.J = (tuple(map(float, J)) if hasattr(J, "__iter__")
                  else (float(J),) * len(lattice.edges))
        if len(self.J) != len(lattice.edges) or not all(map(isfinite, self.J)):
            raise ValueError("Expected one finite coupling per bond")
        self.bonds = [[] for _ in self.spins]
        for (i, j), weight in zip(lattice.edges, self.J):
            if i != j:
                self.bonds[i].append((j, weight))
                self.bonds[j].append((i, weight))

    def magnetization(self):
        return sum(self.spins)

    def energy(self):
        s = self.spins
        return -sum(w * s[i] * s[j] for (i, j), w in zip(self.lattice.edges, self.J))

    def delta_energy(self, i):
        s = self.spins
        return 2 * s[i] * sum(w * s[j] for j, w in self.bonds[i])
