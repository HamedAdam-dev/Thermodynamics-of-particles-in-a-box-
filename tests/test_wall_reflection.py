import numpy as np
 
from gasbox import walls
from utils import N2_MASS, make_state
 
BOX = [1.0, 1.0, 1.0]
 
 
def test_speed_unchanged_after_bounce():
    s = make_state([[-0.1, 0.5, 0.5]], [[-300.0, 40.0, 0.0]])
    speed_before = np.linalg.norm(s.velocity)
    walls.specular(s, BOX)
    assert np.isclose(np.linalg.norm(s.velocity), speed_before)
 
 
def test_lower_wall_overshoot_is_mirrored():
    s = make_state([[-0.1, 0.5, 0.5]], [[-300.0, 0.0, 0.0]])
    walls.specular(s, BOX)
    assert np.isclose(s.position[0, 0], 0.1)          # 0.1 past the wall -> 0.1 back inside
    assert s.velocity[0, 0] > 0                         # now moving into the box
 
 
def test_upper_wall_overshoot_is_mirrored():
    s = make_state([[1.1, 0.5, 0.5]], [[300.0, 0.0, 0.0]])
    walls.specular(s, BOX)
    assert np.isclose(s.position[0, 0], 0.9)
    assert s.velocity[0, 0] < 0
 
 
def test_radius_sets_the_contact_point():
    s = make_state([[0.05, 0.5, 0.5]], [[-300.0, 0.0, 0.0]], radius=0.1)
    walls.specular(s, BOX)
    assert np.isclose(s.position[0, 0], 0.15)          # mirrored about x = r, not x = 0
 
 
def test_impulse_is_2mv_times_weight():
    s = make_state([[-0.1, 0.5, 0.5]], [[-300.0, 0.0, 0.0]])
    impulse = walls.specular(s, BOX, weight=10.0)
    assert np.isclose(impulse[0], 10.0 * 2 * N2_MASS * 300.0, rtol=1e-12, atol=0)
    assert np.all(impulse[1:] == 0)
 
 
def test_never_leaves_box_and_hit_interval_is_2L_over_vx():
    vx, dt, L = 400.0, 1e-5, 1.0
    s = make_state([[0.5, 0.5, 0.5]], [[vx, 0.0, 0.0]])
    hits, n_steps = 0, 20000                            # 0.2 s
    for _ in range(n_steps):
        s.position += s.velocity * dt
        impulse = walls.specular(s, BOX)
        hits += impulse[1] > 0                          # hits on the x = L wall
        assert np.all((s.position >= 0) & (s.position <= L))
    expected = n_steps * dt * vx / (2 * L)              # one hit per round trip of 2L
    assert abs(hits - expected) <= 1
 
 
def test_periodic_wraps_round():
    s = make_state([[1.2, -0.3, 0.5]], [[1.0, 1.0, 0.0]])
    impulse = walls.periodic(s, BOX)
    assert np.allclose(s.position, [[0.2, 0.7, 0.5]])
    assert np.all(impulse == 0)
 