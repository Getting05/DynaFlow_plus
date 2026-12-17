import numpy as np

from dynaflow_plus.config import ReturnSamplerConfig
from dynaflow_plus.data.return_sampler import ReturnSampler


def test_return_sampler_focuses_on_hard_bins():
    cfg = ReturnSamplerConfig(gamma=0.99, horizon=10, memory=64, steepness=25.0, explore=0.5, keep=0.1)
    sampler = ReturnSampler(cfg, bin_count=10, frame_count=100, num_envs=4, max_step_reward=1.0)

    # Env 0-1 visit bin 2 with low reward and falls; Env 2-3 visit bin 7 with high reward
    for t in range(10):
        frames = np.array([20, 22, 70, 72], dtype=np.int64)
        rewards = np.array([0.1, 0.1, 1.0, 1.0], dtype=np.float32)
        term = np.array([t == 5, t == 5, False, False], dtype=bool)
        clip_end = np.zeros(4, dtype=bool)
        timeout = np.zeros(4, dtype=bool)
        probs = sampler.record(frames, rewards, term, clip_end, timeout)

    assert probs is not None
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    # Hard bin 2 must receive much higher sampling probability than easy bin 7
    assert probs[2] > probs[7] * 2.0
    # Explore floor: every bin gets at least explore / bin_count
    assert np.all(probs >= cfg.explore / 10.0 - 1e-6)
