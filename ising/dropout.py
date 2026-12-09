"""Reproducible Metropolis runs for dropout.ipynb. Each job owns one frozen graph."""
from concurrent.futures import ProcessPoolExecutor
import random

import numpy as np

from . import (IsingModel, binder_calculator, dropout_lattice, simulate,
               triangular_torus, triangular_lattice)


def scan_one(job):
    p, L, rep, temps, warmup, measures, seed = job
    graph_seed = f"{seed}/{p}/{L}/{rep}"
    graph = dropout_lattice(triangular_torus(L), p, graph_seed)
    rows = []
    for T in temps:
        model = IsingModel(graph, rng=random.Random(f"{graph_seed}/mc/{T}"))
        calc = binder_calculator()
        simulate(model, T, warmup, measures, [calc])
        rows.append(dict(p=p, L=L, rep=rep, T=T, bonds=len(graph.edges),
                         **calc.get_results()["scalars"]))
    return rows


def scan(settings, workers=4):
    jobs = [(p, L, rep, temps, settings["warmup"], settings["measures"], settings["seed"])
            for p, temps in settings["windows"] for L in settings["sizes"]
            for rep in range(settings["repeats"])]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(scan_one, jobs), 1):
            rows.extend(batch)
            if i % 10 == 0 or i == len(jobs):
                print(f"Графы {i}/{len(jobs)}", end="\r", flush=True)
    return rows


def component_start(graph, rng):
    """Start each connected component in an independently oriented ground state."""
    spins = [0] * graph.size
    for root in range(graph.size):
        if spins[root]:
            continue
        spins[root] = rng.choice((-1, 1))
        stack = [root]
        while stack:
            i = stack.pop()
            for j in graph.neighbors[i]:
                if not spins[j]:
                    spins[j] = spins[i]
                    stack.append(j)
    return spins


def patch_one(job):
    """Stage 3 observables on an open triangular patch of arbitrary radius."""
    p, radius, rep, temps, warmup, measures, seed, start = job
    key = f"patch/{seed}/{p}/{rep}"
    graph = dropout_lattice(triangular_lattice(radius), p, key)
    n = graph.size
    center = graph.positions.index((0, 0))
    rim = [i for i, (x, y) in enumerate(graph.positions)
           if np.isclose(x*x + y*y, radius**2)]
    rows = []
    for T in temps:
        rng = random.Random(f"{key}/mc/{T}")
        spins = component_start(graph, rng) if start == "ordered" else None
        model = IsingModel(graph, spins=spins, rng=rng)
        sample = PatchSample(center, rim)
        simulate(model, T, warmup, measures, [sample])
        e, m, opp, corr = np.asarray(sample.rows).T
        rows.append(dict(p=p, radius=radius, rep=rep, T=T, bonds=len(graph.edges),
                         Energy=e.mean()/n, Heat=e.var()/(n*T*T), Magneto=m.mean()/n,
                         OppCorr=opp.mean(), CenterCorr=corr.mean()))
    return rows


class PatchSample:
    def __init__(self, center, rim):
        self.center, self.rim = center, rim

    def init_model(self, model):
        self.model, self.rows = model, []

    def record_step(self, step):
        s = self.model.spins
        self.rows.append((self.model.energy(), abs(sum(s)), s[0]*s[-1],
                          s[self.center]*sum(s[i] for i in self.rim)/len(self.rim)))


def scan_patch(settings, workers=4):
    jobs = [(p, settings["radius"], rep, settings["temps"], settings["warmup"],
             settings["measures"], settings["seed"], settings["start"])
            for p in settings["probabilities"] for rep in range(settings["repeats"])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [row for batch in pool.map(patch_one, jobs) for row in batch]
