"""ECHO loss for the verl engine-worker path.

ECHO (Environment Cross-entropy Hybrid Objective, microsoft/echo-rl) augments
the policy-gradient objective with a next-token cross-entropy on
environment/observation tokens -- the tool results interleaved into a
multi-turn response that the model conditions on (``response_mask=0``) but is
never policy-trained on:

    L_ECHO = L_policy + env_loss_coeff * L_Env
    L_Env  = mean_i [ -(1/|O_i|) * sum_{t in O'_i} log p(x_t | x_<t) ]

The env log-probs come from the same forward pass as the policy loss, so the
overhead is one extra masked sum.

``echo_ppo_loss`` wraps verl's stock ``ppo_loss`` (same ``(config,
model_output, data, dp_group)`` signature; pinned against ``verl==0.8.0``)
and is installed onto the actor via ``ActorRolloutRefWorker.set_loss_fn``
in ``AgentCoreTrainer.init_workers``.
"""

import torch

# verl==0.8.0 engine-worker loss surface. If these imports break on a verl
# upgrade, re-check verl/workers/utils/losses.py and engine_workers.set_loss_fn.
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding


def compute_env_ce_loss(
    log_prob: torch.Tensor,
    env_mask: torch.Tensor,
    env_token_count: torch.Tensor,
    dp_size: int = 1,
    global_batch_size: int | None = None,
) -> torch.Tensor:
    """Environment-prediction cross-entropy (the ECHO ``L_Env`` term).

    Args:
        log_prob: (bsz, response_len) log p(x_t | x_<t) of the actually
            observed response tokens (already left-shifted by verl's
            ``no_padding_2_padding``).
        env_mask: (bsz, response_len) 1 on trainable env-token positions O'.
        env_token_count: (bsz,) FULL observation-token count |O| per sequence.
            Using |O| (not ``env_mask.sum()``) keeps the per-sequence loss
            magnitude stable when O' is a subset of O.
        dp_size: data-parallel size, for global-batch-invariant scaling.
        global_batch_size: global batch size. When None (single-DP/local use),
            falls back to the number of sequences that have env tokens.

    Returns:
        Scalar loss, aggregated seq-mean over the global batch (mirrors
        verl ``agg_loss``'s "seq-mean-token-sum" normalization:
        ``sum_i seq_loss_i / global_batch_size * dp_size``).
    """
    env_mask = env_mask.to(log_prob.dtype)
    seq_env_nll = -(log_prob * env_mask).sum(dim=-1)
    denom = env_token_count.to(log_prob.dtype).clamp(min=1.0)
    seq_env_loss = seq_env_nll / denom

    seq_mask = (env_token_count > 0).to(log_prob.dtype)
    if global_batch_size is None:
        global_batch_size = seq_mask.sum().clamp(min=1.0)
    return (seq_env_loss * seq_mask).sum() / global_batch_size * dp_size


def echo_ppo_loss(config, model_output, data, dp_group=None):
    """verl loss_fn: stock ``ppo_loss`` + ``env_loss_coeff * L_Env``.

    Batch-level normalization note: the seq-mean denominator is the full
    ``global_batch_size`` (verl's DP-invariant convention), so sequences
    without env tokens dilute L_Env slightly; the coefficient absorbs this
    in practice.
    """
    policy_loss, metrics = ppo_loss(config=config, model_output=model_output, data=data, dp_group=dp_group)

    echo = getattr(config, "echo", None)
    if echo is None or not echo.enable or "env_mask" not in data:
        return policy_loss, metrics

    # Same log-probs ppo_loss used (cheap re-slice of the shared forward pass).
    log_prob = no_padding_2_padding(model_output["log_probs"], data)

    dp_size = tu.get_non_tensor_data(data=data, key="dp_size", default=1)
    global_batch_size = tu.get_non_tensor_data(data=data, key="global_batch_size", default=None)
    env_loss = compute_env_ce_loss(
        log_prob=log_prob,
        env_mask=data["env_mask"],
        env_token_count=data["env_token_count"],
        dp_size=dp_size,
        global_batch_size=global_batch_size,
    )
    policy_loss = policy_loss + echo.env_loss_coeff * env_loss

    # SUM when normalized by global batch info (matches ppo_loss's convention).
    aggregation = AggregationType.SUM if (dp_size > 1 or global_batch_size is not None) else AggregationType.MEAN
    metrics["actor/echo_env_loss"] = Metric(value=env_loss, aggregation=aggregation)
    metrics["actor/echo_env_coeff"] = echo.env_loss_coeff
    return policy_loss, metrics
