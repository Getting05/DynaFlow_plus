import numpy as np
import torch

from dynaflow_plus.models.policy import DynaFlowPolicy
from dynaflow_plus.models.value import ValueNet


def test_policy_zero_init_and_shapes():
    policy = DynaFlowPolicy(
        flow_state_dim=73, obs_dim=97, cond_dim=42, act_dim=29,
        d_model=128, n_heads=4, depth=2, action_clip=4.0,
    )
    policy.initialize_weights()
    torch.manual_seed(0)
    B, H = 6, 5
    x_t = torch.randn((B, H, 73))
    obs = torch.randn((B, 97))
    cond = torch.randn((B, 42))
    t = torch.linspace(0.0, 1.0, B).unsqueeze(-1)

    out = policy(x_t, obs, cond, t)
    assert out.shape == (B, H, 29)
    np.testing.assert_allclose(out.detach().numpy(), 0.0, atol=1e-6)


def test_value_net_nonnegative():
    vnet = ValueNet(in_dim=97 + 8 * 38, hidden_dims=(128, 64))
    obs = torch.randn((10, 97))
    ref_win = torch.randn((10, 8 * 38))
    v = vnet(obs, ref_win)
    assert v.shape == (10,)
    assert bool(torch.all(v >= 0.0))
