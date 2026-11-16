import json

import pytest

from quantum import ibm_hardware


def test_skips_cleanly_without_credentials(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("IBM_QUANTUM_TOKEN", raising=False)
    monkeypatch.delenv("QISKIT_IBM_TOKEN", raising=False)
    monkeypatch.setattr(ibm_hardware, "load_env_file", lambda: None)
    try:                                                   # no saved account either
        import qiskit_ibm_runtime

        def no_account(*a, **k):
            raise RuntimeError("no saved account")
        monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", no_account)
    except ImportError:
        pass
    out = tmp_path / "run.json"
    assert ibm_hardware.main(["--out", str(out)]) == 0
    assert "SKIPPED" in capsys.readouterr().out
    assert not out.exists()


def test_noisy_device_run_is_scored_against_bruteforce(tmp_path):
    pytest.importorskip("qiskit_ibm_runtime")
    out = tmp_path / "fake.json"
    assert ibm_hardware.main(["--fake", "--shots", "1024", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["is_real_hardware"] is False and r["job_id"] is None
    res = r["results"]
    assert res["ideal_simulator"]["p_optimal"] == pytest.approx(0.09129, abs=1e-4)   # the committed table cell
    assert res["noisy_device_simulation"]["p_optimal"] > 5 * res["uniform_random"]["p_optimal"]
    assert r["exact"]["n_optimal"] == 1 and r["circuit"]["transpiled_two_qubit_gates"] > r["circuit"]["logical_two_qubit_gates"]
    assert res["ideal_simulator"]["optimal_rank"] == 1 and res["uniform_random"]["optimal_rank"] is None


def test_score_ranks_the_optimum_by_frequency():
    import numpy as np
    E = np.array([0.5, 0.0, 0.2, 0.9])                     # pattern 1 is optimal
    s = ibm_hardware.score({0: 50, 2: 30, 1: 15, 3: 5}, E)
    assert s["optimal_rank"] == 3 and s["p_optimal"] == 0.15 and s["top_pattern_is_optimal"] is False
    assert ibm_hardware.score({0: 10, 2: 5}, E)["optimal_rank"] is None
