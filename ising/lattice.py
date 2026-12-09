"""Undirected graphs. Each physical bond appears once in edges."""
from math import sqrt
from operator import index
import random

class Lattice:
    def __init__(self, size, edges, positions=None, *, boundary="custom", shape=None):
        self.size = index(size)
        if self.size < 1:
            raise ValueError("A lattice needs at least one vertex")
        self.positions = None if positions is None else tuple(positions)
        if self.positions is not None and len(self.positions) != self.size:
            raise ValueError("Expected one position per vertex")
        self.boundary = boundary
        self.shape = shape
        self.edges = tuple((index(i), index(j)) for i, j in edges)
        neighbors = [[] for _ in range(self.size)]
        for i, j in self.edges:
            if not (0 <= i < self.size and 0 <= j < self.size):
                raise ValueError(f"Invalid edge {(i, j)}")
            # A self-bond contributes constant energy and no flip cost.
            if i != j:
                neighbors[i].append(j)
                neighbors[j].append(i)
        self.neighbors = tuple(map(tuple, neighbors))


def chain_lattice(n, periodic=True):
    edges = [(i, i + 1) for i in range(n - 1)]
    if periodic:
        edges.append((n - 1, 0))
    return Lattice(n, edges, [(i, 0) for i in range(n)],
                   boundary="periodic" if periodic else "open")


def square_lattice(m, n, periodic=True):
    if min(m, n) < 1:
        raise ValueError("Expected positive dimensions")
    positions = [(x, y) for y in range(m) for x in range(n)]
    edges = []
    for i, (x, y) in enumerate(positions):
        # A single row/column represents a chain without transverse bonds.
        if n > 1 and (periodic or x + 1 < n):
            edges.append((i, y * n + (x + 1) % n))
        if m > 1 and (periodic or y + 1 < m):
            edges.append((i, ((y + 1) % m) * n + x))
    return Lattice(m * n, edges, positions, shape=(m, n),
                   boundary="periodic" if periodic else "open")


def _hex_patch(radius, honeycomb):
    if radius < 1:
        raise ValueError("Expected radius >= 1")
    axis = range(-radius, radius + 1)
    nodes = [(q, r) for q in axis for r in axis
             if abs(q + r) <= radius and (not honeycomb or (q - r) % 3)]
    ids = {node: i for i, node in enumerate(nodes)}
    edges = []
    for i, (q, r) in enumerate(nodes):
        for other in ((q + 1, r), (q, r + 1), (q + 1, r - 1)):
            if other in ids:
                edges.append((i, ids[other]))
    positions = [(q + r / 2, sqrt(3) * r / 2) for q, r in nodes]
    return Lattice(len(nodes), edges, positions, boundary="open")


def triangular_lattice(radius):
    return _hex_patch(radius, False)


def honeycomb_lattice(radius):
    return _hex_patch(radius, True)


def dropout_lattice(base_lattice, p, seed=None):
    """Independently delete each bond with probability p, keeping all vertices."""
    if not 0 <= p <= 1:
        raise ValueError("Expected 0 <= p <= 1")
    rng = random.Random(seed)
    edges = [edge for edge in base_lattice.edges if rng.random() >= p]
    return Lattice(base_lattice.size, edges, base_lattice.positions,
                   boundary=base_lattice.boundary, shape=base_lattice.shape)


def triangular_torus(L):
    """Periodic L by L triangular lattice, three forward bonds per site."""
    if L < 3:
        raise ValueError("Expected L >= 3")
    def site(q, r):
        return (q % L) * L + r % L
    edges, positions = [], []
    for q in range(L):
        for r in range(L):
            positions.append((q + r / 2, sqrt(3) * r / 2))
            for dq, dr in ((1, 0), (0, 1), (1, -1)):
                edges.append((site(q, r), site(q + dq, r + dr)))
    return Lattice(L * L, edges, positions, boundary="periodic")


def make_lattice(params):
    graph = _base_lattice(params)
    if "p" in params:
        return dropout_lattice(graph, params["p"], params["graph_seed"])
    return graph


def _base_lattice(params):
    kind = params.get("geometry", "square")
    periodic = params.get("periodic", True)
    if kind == "triangular_torus":
        return triangular_torus(params["L"])
    if kind == "square":
        return square_lattice(params["m"], params["n"], periodic)
    if kind == "chain":
        return chain_lattice(params["n"], periodic)
    if kind in ("triangular", "honeycomb"):
        if params.get("periodic", False):
            raise ValueError("Hexagonal patches have open boundaries")
        build = triangular_lattice if kind == "triangular" else honeycomb_lattice
        return build(params["radius"])
    if kind == "graph":
        return Lattice(params["size"], params["edges"], params.get("positions"))
    raise ValueError(f"Unknown geometry: {kind}")
