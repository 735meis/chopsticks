"""PID baseline and RL policy both catch the booster in nominal conditions (fresh seeds)."""
import numpy as np
import pytest

from ml.landing_env import make_scenario, run_episode
from ml.pid_controller import PIDLander
from ml.rl_policy import RLLander
from quantum.thruster_allocation import TableAllocator

SEEDS = range(9_000, 9_010)


@pytest.mark.parametrize("make", [PIDLander, RLLander], ids=["pid", "rl"])
def test_nominal_catch(make):
    sc = make_scenario(None, {})
    results = [run_episode(make(), sc, seed=s) for s in SEEDS]
    assert all(r["success"] for r in results), [r["outcome"] for r in results]


@pytest.mark.parametrize("make", [PIDLander, RLLander], ids=["pid", "rl"])
def test_nominal_catch_with_precomputed_qaoa_table(make):
    alloc = TableAllocator(source="qaoa")
    sc = make_scenario(None, {"wind": 10.0, "x_offset": -40.0})
    assert sum(run_episode(make(), sc, seed=s, allocator=alloc)["success"] for s in SEEDS) >= 9


def test_rl_runtime_is_numpy_only():
    import subprocess
    import sys
    code = ("import sys; from ml.rl_policy import RLLander; import numpy as np; "
            "RLLander().act(np.zeros(11)); print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=__import__("pathlib").Path(__file__).resolve().parents[1])
    assert out.stdout.strip() == "False"


def test_zero_residual_flies_exactly_like_the_pid():
    w = {"W0": np.zeros((8, 15)), "b0": np.zeros(8), "W1": np.zeros((4, 8)), "b1": np.zeros(4), "res_scale": 0.5}
    sc = make_scenario(None, {"wind": 12.0, "x_offset": 60.0})
    rl, pid = run_episode(RLLander(weights=w), sc, seed=3), run_episode(PIDLander(), sc, seed=3)
    assert rl["outcome"] == pid["outcome"] and rl["catch_state"] == pid["catch_state"]
