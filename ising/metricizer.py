from copy import copy
import random

from metricizer import metricizer as Experiment, DEFAULT_N_THERM, DEFAULT_N_MEAS
from .lattice import make_lattice
from .model import IsingModel
from .metropolis import simulate


class metricizer(Experiment):
    """Reuse the existing table/tree traversal, plotting and result format."""

    geometry_fields = ("vertices", "bonds", "boundary")

    def __init__(self, calculator_list, config, lattice_factory=make_lattice):
        super().__init__(calculator_list, config)
        self.lattice_factory = lattice_factory

    def _run_point(self, params):
        p = {"n_therm": DEFAULT_N_THERM, "n_meas": DEFAULT_N_MEAS, **params}
        p.pop("variables", None)

        lattice = self.lattice_factory(p)
        rng = random.Random(p.get("seed"))
        model = IsingModel(lattice, J=p.get("J", 1), spins=p.get("spins"), rng=rng)
        self.calculator_instance_list = (list(self.factory(p)) if self.factory else
                                         [cls() for cls in self.calculator_list])
        simulate(model, p["T"], p["n_therm"], p["n_meas"], self.calculator_instance_list)
        result = self.get_stage_results()
        row = dict(vertices=lattice.size, bonds=len(lattice.edges), boundary=lattice.boundary)
        reserved = set(p) | {"variables", "curves"}
        conflicts = (reserved & row.keys()) | ((reserved | row.keys()) & result["scalars"].keys())
        if conflicts:
            raise ValueError(f"Reserved column names: {conflicts}")
        row.update(result["scalars"])
        if result["curves"]:
            row["curves"] = result["curves"]
        return row

    def show(self, run_name, x=None):
        # The original plotter excludes configuration fields from the metric axes.
        view = copy(self)
        view.config = {**self.config, run_name: {
            **self.config[run_name], **dict.fromkeys(self.geometry_fields)
        }}
        return Experiment.show(view, run_name, x)
