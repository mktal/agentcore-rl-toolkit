"""AgentCore-specific configuration dataclasses for verl integration."""

from dataclasses import dataclass, field
from typing import Optional

from verl.base_config import BaseConfig
from verl.workers.config.actor import FSDPActorConfig, McoreActorConfig
from verl.workers.config.rollout import RolloutConfig


@dataclass
class AgentCoreConfig(BaseConfig):
    """Configuration for AgentCore rollout mode.

    These fields live under ``actor_rollout_ref.rollout.agentcore.*``.
    """

    agent_runtime_arn: str = ""
    s3_bucket: str = ""
    reqs_per_sec: int = 25
    max_pool_connections: int = 10
    max_rollout_time: int = 1800
    gateway_port: int = 9090
    gateway_store: str = "memory"
    gateway_cumulative_token_mode: bool = False
    gateway_renderer_model_family: str = "auto"


@dataclass
class AgentCoreRolloutConfig(RolloutConfig):
    """RolloutConfig extended with an ``agentcore`` field.

    The official verl ``RolloutConfig`` doesn't know about AgentCore; this
    subclass adds the typed ``agentcore`` field so Hydra's
    ``omega_conf_to_dataclass`` can instantiate the rollout config without
    raising ``TypeError: unexpected keyword argument 'agentcore'``.
    """

    agentcore: AgentCoreConfig = field(default_factory=AgentCoreConfig)


@dataclass
class EchoConfig(BaseConfig):
    """ECHO (Environment Cross-entropy Hybrid Objective) auxiliary loss.

    Adds ``env_loss_coeff * L_Env`` to the policy loss, where ``L_Env`` is a
    next-token cross-entropy over environment/observation tokens (response
    tokens with ``response_mask=0``, i.e. tool results the model conditioned
    on but is not policy-trained on). Shares the policy forward pass, so the
    compute overhead is negligible. See microsoft/echo-rl.

    These fields live under ``actor_rollout_ref.actor.echo.*``.
    """

    enable: bool = False
    # The paper's lambda; productive range 0.01-0.05.
    env_loss_coeff: float = 0.05


# AgentCore mode can dispatches one agent trace into multiple sequences.
# However, verl split a global batch into ppo mini batches where each batch
# has ``ppo_mini_batch_size`` sequences, the number of ppo mini steps is
# not fixed under AgentCore mode.
# ``ppo_mini_steps`` enables user to explicitly control how many ppo mini
# steps per global batch.
_AGENTCORE_ACTOR_FIELDS = {"ppo_mini_steps", "echo"}


@dataclass
class AgentCoreMcoreActorConfig(McoreActorConfig):
    """McoreActorConfig extended with ``ppo_mini_steps`` and ``echo``."""

    _mutable_fields = McoreActorConfig._mutable_fields | _AGENTCORE_ACTOR_FIELDS
    ppo_mini_steps: Optional[int] = None
    echo: EchoConfig = field(default_factory=EchoConfig)


@dataclass
class AgentCoreFSDPActorConfig(FSDPActorConfig):
    """FSDPActorConfig extended with ``ppo_mini_steps`` and ``echo``."""

    _mutable_fields = FSDPActorConfig._mutable_fields | _AGENTCORE_ACTOR_FIELDS
    ppo_mini_steps: Optional[int] = None
    echo: EchoConfig = field(default_factory=EchoConfig)
