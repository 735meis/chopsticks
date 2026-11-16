"""Physics core: shapes, determinism and every termination path."""
import math

import numpy as np
import pytest

from ml.landing_env import (MAX_TIME, OBS_DIM, TOWER_HALF_W, TOWER_X, BoosterSim, NoRCS, make_scenario,
                            run_episode, tower_clearance)


class Hold:
    """Constant action controller."""
    def __init__(self, a):
        self.a = np.asarray(a, float)

    def reset(self):
        pass

    def act(self, obs):
        return self.a


def _sim(x_offset=0.0, **kw):
    sim = BoosterSim()
    obs = sim.reset(np.random.default_rng(0), make_scenario(None, {"x_offset": x_offset, "wind": 0.0, **kw}))
    return sim, obs


def test_reset_and_step_shapes():
    sim, obs = _sim()
    assert obs.shape == (OBS_DIM,) and np.all(np.isfinite(obs))
    obs2 = sim.step(np.array([5.0, -5.0, 9.0, -9.0]))                     # out-of-range actions get clipped
    assert obs2.shape == (OBS_DIM,) and np.all(np.isfinite(obs2))
    assert sim.t == pytest.approx(0.1) and not sim.done


def test_scenario_validation():
    with pytest.raises(ValueError):
        make_scenario(None, {"not_a_key": 1.0})
    sc = make_scenario(np.random.default_rng(1), {"randomize": True, "wind": 7.0})
    assert sc["wind"] == 7.0 and 0.8 <= sc["mass_factor"] <= 1.3


def test_episode_is_deterministic_for_a_seed():
    sc = make_scenario(np.random.default_rng(3))
    a = run_episode(Hold([0.0, 0.0, 0.0, 0.0]), sc, seed=11, record=True)
    b = run_episode(Hold([0.0, 0.0, 0.0, 0.0]), sc, seed=11, record=True)
    assert a["frames"] == b["frames"] and a["outcome"] == b["outcome"]


def test_slow_aligned_arrival_is_caught():
    sim, _ = _sim()
    sim.s = np.array([0.5, 0.05, 0.3, -2.5, 0.01, 0.0])
    sim.step(np.zeros(4))
    assert sim.done and sim.outcome == "caught" and sim.violations == []
    assert sim.summary()["success"] is True


@pytest.mark.parametrize("state, violation", [
    ([0.0, 0.05, 3.0, -2.5, 0.0, 0.0], "vx"),
    ([4.0, 0.05, 0.0, -2.5, 0.0, 0.0], "x"),
    ([0.0, 0.5, 0.0, -8.0, 0.0, 0.0], "vy"),
    ([0.0, 0.05, 0.0, -2.5, math.radians(10), 0.0], "theta"),
])
def test_arrival_outside_catch_limits_is_missed(state, violation):
    sim, _ = _sim()
    sim.s = np.array(state)
    sim.step(np.zeros(4))
    assert sim.done and sim.outcome == "missed_catch" and violation in sim.violations


def test_tower_collision():
    sim, _ = _sim()
    sim.s = np.array([12.0, 30.0, 0.0, -10.0, 0.0, 0.0])
    sim.step(np.zeros(4))
    assert sim.done and sim.outcome == "tower_collision"


def test_collision_uses_the_whole_body_not_just_the_pins():
    # pins well clear of the tower; tilting away swings the 64 m tail into it
    assert tower_clearance(2.0, 30.0, 0.0) > 5.0
    assert tower_clearance(2.0, 30.0, math.radians(-12)) <= 0.0
    # directly above the tower: clear once the tail is above the rod, contact below that
    assert tower_clearance(TOWER_X, 140.0, 0.0) > 0.0
    assert tower_clearance(TOWER_X, 100.0, 0.0) <= 0.0


def test_collision_stops_at_first_contact():
    sim, _ = _sim()
    assert tower_clearance(7.0, 20.0, 0.0) > 0.5
    sim.s = np.array([7.0, 20.0, 40.0, -5.0, 0.0, 0.0])                   # sliding sideways into the tower
    sim.step(np.zeros(4))
    assert sim.done and sim.outcome == "tower_collision"
    x, y, *_ = sim.s
    assert abs(tower_clearance(x, y, sim.s[4])) < 0.05                    # no tunnelling through the steel
    c = sim.summary()["tower_contact"]
    assert c is not None and abs(c["x"] - (TOWER_X - TOWER_HALF_W)) < 0.05


def test_uncontrolled_fall_is_not_a_catch():
    r = run_episode(Hold([-1.0, 0.0, 0.0, 0.0]), make_scenario(None, {"x_offset": 0.0}), seed=0, allocator=NoRCS())
    assert r["outcome"] == "missed_catch" and "vy" in r["violations"] and r["time"] < MAX_TIME


def test_timeout():
    r = run_episode(Hold([1.0, 0.0, 0.0, 0.0]), make_scenario(None, {"x_offset": 0.0}), seed=0)
    assert r["outcome"] in ("timeout", "lost_control") and not r["success"]


def test_gymnasium_env_contract():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    from ml.landing_env import BoosterLandingEnv
    env = BoosterLandingEnv()
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=5)
    total, done = 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total += r
        done = term or trunc
    assert np.isfinite(total) and term
