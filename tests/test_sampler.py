import mlx.core as mx

from megaqwen.sampler import TURBO_SIGMAS, base_schedule, euler_step, turbo_schedule


def test_turbo_schedule_matches_checkpoint():
    s = turbo_schedule()
    assert s.steps == 8
    assert s.sigmas.shape == (9,)
    assert float(s.sigmas[-1]) == 0.0
    for got, want in zip(s.sigmas[:-1].tolist(), TURBO_SIGMAS):
        assert abs(got - want) < 1e-6
    # strictly decreasing
    assert all(float(s.sigmas[i]) > float(s.sigmas[i + 1]) for i in range(8))


def test_base_schedule_shape_and_terminal():
    s = base_schedule(40, seq_len=4096)
    assert s.steps == 40
    assert s.sigmas.shape == (41,)
    vals = s.sigmas.tolist()
    assert abs(vals[0] - 1.0) < 1e-6
    assert abs(vals[-2] - 0.02) < 2e-3
    assert vals[-1] == 0.0
    assert all(vals[i] > vals[i + 1] for i in range(40))


def test_euler_step_direction():
    x = mx.array([1.0, 2.0])
    v = mx.array([1.0, -1.0])
    out = euler_step(x, v, 1.0, 0.5)
    assert mx.allclose(out, mx.array([0.5, 2.5]))


def test_seq_len_changes_shift():
    a = base_schedule(40, seq_len=256)
    b = base_schedule(40, seq_len=4096)
    # larger image -> larger shift -> sigmas stay closer to 1 at the same step
    assert float(b.sigmas[10]) > float(a.sigmas[10])
