"""Agent options added after the main freeze. config.AgentCfg is frozen, so they live in a subclass
whose defaults keep the frozen behaviour."""
from dataclasses import asdict, dataclass, replace

from .config import AgentCfg


@dataclass(frozen=True)
class ExtAgentCfg(AgentCfg):
    history: int = 0                    # earlier emergencies with the same aggregator (history.py)
    prompt: str = "p2"                  # prompt version of the LLM proposer (llm_proposer.py)


def with_ext(cfg, **kw):
    """cfg with agent options of ExtAgentCfg set (an AgentCfg is converted)."""
    a = asdict(cfg.agent)
    return replace(cfg, agent=ExtAgentCfg(**{**a, **kw}))


def plain(agent):
    """The frozen AgentCfg part of an agent config."""
    return AgentCfg(**{k: v for k, v in asdict(agent).items() if k in AgentCfg.__dataclass_fields__})
