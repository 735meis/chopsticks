"""The thruster QUBO must equal the brute-force allocation cost, and the committed QAOA table must hold up."""
import json

import numpy as np
import pytest

from ml.landing_env import N_RCS, ExactAllocator
from quantum.thruster_allocation import TABLE_PATH, TableAllocator, qubo_terms

PATTERNS = ((np.arange(2 ** N_RCS)[:, None] >> np.arange(N_RCS)) & 1).astype(float)


def _qubo_energy(u):
    const, lin, quad = qubo_terms(u)
    return const + PATTERNS @ lin + np.einsum("bi,ij,bj->b", PATTERNS, quad, PATTERNS)


@pytest.mark.parametrize("u", [(0.0, 0.0), (1.0, -1.0), (0.37, 0.81), (-0.6, 0.2)])
def test_qubo_expansion_equals_bruteforce_cost(u):
    assert np.allclose(_qubo_energy(u), ExactAllocator().costs(u), atol=1e-12)


def test_qiskit_quadratic_program_matches():
    pytest.importorskip("qiskit_optimization")
    from quantum.thruster_allocation import build_qubo, qubo_energies
    u = (0.4, -0.3)
    assert np.allclose(qubo_energies(build_qubo(u)), ExactAllocator().costs(u), atol=1e-9)


def test_committed_table_matches_bruteforce_everywhere():
    table = json.loads(TABLE_PATH.read_text())
    exact = ExactAllocator()
    bits_to_int = lambda bits: int(sum(b << j for j, b in enumerate(bits)))   # noqa: E731  little-endian
    assert len(table["table"]) == table["grid"]["n"] ** 2 == table["summary"]["cells"]
    n_match = 0
    for row in table["table"]:
        E = exact.costs(row["u"])
        assert E[bits_to_int(row["exact"])] == pytest.approx(E.min(), abs=1e-9)
        gap = E[bits_to_int(row["qaoa"])] - E.min()
        assert gap == pytest.approx(row["gap"], abs=1e-5)
        n_match += gap < 1e-9
    assert n_match / len(table["table"]) == pytest.approx(table["summary"]["match_rate"], abs=1e-4)


def test_table_allocator_lookup():
    table = json.loads(TABLE_PATH.read_text())
    alloc = TableAllocator(table)
    for row in table["table"][::37]:
        assert alloc(row["u"]).tolist() == row["qaoa"]
    assert alloc((5.0, -5.0)).tolist() == alloc((1.0, -1.0)).tolist()     # clipped to the grid edge


def test_live_qaoa_cell_matches_bruteforce():
    pytest.importorskip("qiskit_aer")
    from quantum.thruster_allocation import solve_cell
    r = solve_cell((0, (0.5, -0.25), 0.05, 2, 1024))
    assert r["match"] and r["gap"] == 0.0
    assert r["p_optimal"] > 1 / 2 ** N_RCS                                  # better than uniform guessing
