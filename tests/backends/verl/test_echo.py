"""Unit tests for the ECHO objective in the verl backend.

Covers: env-mask derivation in the loop manager's segment merge, the numerical
behavior of ``compute_env_ce_loss`` (|O| normalizer, zero-obs rows, DP scaling),
and ``echo_ppo_loss``'s disabled/enabled paths. Requires torch + verl (skipped
otherwise); no GPU, no Ray.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")


# ---------------------------------------------------------------------------
# compute_env_ce_loss numerics
# ---------------------------------------------------------------------------


def test_env_ce_exact_value_and_zero_obs_row():
    from agentcore_rl_toolkit.backends.verl.losses import compute_env_ce_loss

    log_prob = torch.tensor(
        [
            [-0.5, -1.0, -2.0, -3.0],
            [-9.0, -9.0, -9.0, -9.0],  # no env tokens: must contribute 0
        ]
    )
    env_mask = torch.tensor([[0, 1, 1, 0], [0, 0, 0, 0]])
    env_token_count = torch.tensor([2.0, 0.0])

    loss = compute_env_ce_loss(log_prob, env_mask, env_token_count)
    # row0: -(-1.0 + -2.0)/2 = 1.5; row1 excluded; local denom = 1 seq with env tokens
    assert torch.isclose(loss, torch.tensor(1.5))


def test_env_ce_full_count_scales_subset_mask_down():
    """O' subset of O: the |O| normalizer must scale the loss down, not renormalize."""
    from agentcore_rl_toolkit.backends.verl.losses import compute_env_ce_loss

    log_prob = torch.tensor([[-0.5, -1.0, -2.0, -3.0]])
    full_mask = torch.tensor([[0, 1, 1, 0]])
    subset_mask = torch.tensor([[0, 1, 0, 0]])
    count = torch.tensor([2.0])  # |O| stays 2 in both cases

    full_loss = compute_env_ce_loss(log_prob, full_mask, count)  # (1+2)/2 = 1.5
    subset_loss = compute_env_ce_loss(log_prob, subset_mask, count)  # 1/2 = 0.5
    assert torch.isclose(full_loss, torch.tensor(1.5))
    assert torch.isclose(subset_loss, torch.tensor(0.5))  # NOT 1.0 (renormalized)


def test_env_ce_global_batch_and_dp_scaling():
    """Mirrors agg_loss seq-mean semantics: sum_i seq_loss_i / global_bsz * dp_size."""
    from agentcore_rl_toolkit.backends.verl.losses import compute_env_ce_loss

    log_prob = torch.tensor([[-1.0, -2.0], [-4.0, 0.0]])
    env_mask = torch.tensor([[1, 1], [1, 0]])
    count = torch.tensor([2.0, 1.0])
    # seq losses: (1+2)/2 = 1.5 and 4/1 = 4.0

    loss = compute_env_ce_loss(log_prob, env_mask, count, dp_size=1, global_batch_size=4)
    assert torch.isclose(loss, torch.tensor((1.5 + 4.0) / 4))
    loss_dp = compute_env_ce_loss(log_prob, env_mask, count, dp_size=2, global_batch_size=4)
    assert torch.isclose(loss_dp, torch.tensor((1.5 + 4.0) / 4 * 2))


# ---------------------------------------------------------------------------
# echo_ppo_loss wrapper
# ---------------------------------------------------------------------------


class _EchoCfg:
    def __init__(self, enable, coeff=0.05):
        self.enable = enable
        self.env_loss_coeff = coeff


class _ActorCfg:
    def __init__(self, echo):
        self.echo = echo


def _stub_ppo_loss(config, model_output, data, dp_group=None):
    return torch.tensor(7.0), {"actor/pg_loss": 7.0}


def test_echo_ppo_loss_disabled_returns_stock_result(monkeypatch):
    from agentcore_rl_toolkit.backends.verl import losses

    monkeypatch.setattr(losses, "ppo_loss", _stub_ppo_loss)

    data = {"env_mask": torch.ones(1, 2)}  # present, but echo disabled
    loss, metrics = losses.echo_ppo_loss(_ActorCfg(_EchoCfg(enable=False)), {}, data)
    assert loss.item() == 7.0
    assert "actor/echo_env_loss" not in metrics

    # enabled but no env_mask in the batch: also a no-op
    loss, metrics = losses.echo_ppo_loss(_ActorCfg(_EchoCfg(enable=True)), {}, {})
    assert loss.item() == 7.0
    assert "actor/echo_env_loss" not in metrics


def test_echo_ppo_loss_adds_scaled_env_term(monkeypatch):
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu

    from agentcore_rl_toolkit.backends.verl import losses

    monkeypatch.setattr(losses, "ppo_loss", _stub_ppo_loss)
    # bypass the padding reshape: hand echo_ppo_loss the padded log_prob directly
    monkeypatch.setattr(losses, "no_padding_2_padding", lambda tensor, data: tensor)

    log_prob = torch.tensor([[-1.0, -2.0, -3.0]])
    data = TensorDict(
        {
            "env_mask": torch.tensor([[0, 1, 1]]),
            "env_token_count": torch.tensor([2.0]),
        },
        batch_size=1,
    )
    tu.assign_non_tensor_data(data, "dp_size", 1)
    tu.assign_non_tensor_data(data, "global_batch_size", 1)

    config = _ActorCfg(_EchoCfg(enable=True, coeff=0.05))
    loss, metrics = losses.echo_ppo_loss(config, {"log_probs": log_prob}, data)

    env_loss = (2.0 + 3.0) / 2.0  # 2.5
    assert torch.isclose(loss, torch.tensor(7.0 + 0.05 * env_loss))
    assert metrics["actor/echo_env_loss"].aggregate() == pytest.approx(env_loss)
    assert metrics["actor/echo_env_coeff"] == 0.05


# ---------------------------------------------------------------------------
# loop-manager env-mask derivation
# ---------------------------------------------------------------------------


def _loop_manager_cls():
    pytest.importorskip("rllm_model_gateway")
    from agentcore_rl_toolkit.backends.verl.loop_manager import AgentCoreLoopManager

    return AgentCoreLoopManager


def test_merge_steps_env_mask_marks_delta_obs():
    cls = _loop_manager_cls()
    steps = [
        {"step_index": 0, "prompt_ids": [1, 2, 3], "response_ids": [4, 5], "response_logprobs": [-0.1, -0.2]},
        # prefix extension: obs [6, 8] then action [7]
        {"step_index": 1, "prompt_ids": [1, 2, 3, 4, 5, 6, 8], "response_ids": [7], "response_logprobs": [-0.3]},
    ]
    segments = cls._merge_steps_to_segments(steps)
    assert len(segments) == 1
    seg = segments[0]
    assert seg["response_ids"] == [4, 5, 6, 8, 7]
    assert seg["response_mask"] == [1, 1, 0, 0, 1]
    assert seg["env_mask"] == [0, 0, 1, 1, 0]

    env_mask, env_token_count = cls._derive_env_mask(seg)
    assert env_mask == [0, 0, 1, 1, 0]
    assert env_token_count == 2


def test_merge_steps_non_prefix_fork_has_no_env_tokens():
    cls = _loop_manager_cls()
    steps = [
        {"step_index": 0, "prompt_ids": [1, 2], "response_ids": [9], "response_logprobs": []},
        # NOT a prefix extension (e.g. context compression): opens a new segment
        {"step_index": 1, "prompt_ids": [8, 8], "response_ids": [5], "response_logprobs": []},
    ]
    segments = cls._merge_steps_to_segments(steps)
    assert len(segments) == 2
    assert segments[1]["env_mask"] == [0]
    assert cls._derive_env_mask(segments[1]) == ([0], 0)
