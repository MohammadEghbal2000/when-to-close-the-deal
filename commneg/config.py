"""All tunable parameters in one place.

Every number here is either taken from Proposal v2 (marked [v2]) or is a
simulator choice that v2 leaves open (marked [choice]). Choices must be frozen
and registered before any test run.
"""
from dataclasses import dataclass, field, asdict, replace
from typing import Tuple

# [E1] Real-LLM backend, used only by the offline bank scripts (never inside the simulation loop).
# Pinned dated snapshot; temperature 0; every response cached under bank/.
LLM_PROVIDER = "openai"
LLM_MODEL_ID = "gpt-4.1-mini-2025-04-14"
LLM_PROMPT_VERSION = "v1"
# Second extractor for the sensitivity analysis (extraction only; the bank texts stay from LLM_MODEL_ID).
LLM_MODEL_ID_SENS = "gpt-4o-mini-2024-07-18"


@dataclass(frozen=True)
class DomainCfg:
    R_kw: float = 400.0                 # [v2] required flexibility
    win_start_min: int = 18 * 60        # [v2] 18:00
    win_end_min: int = 20 * 60          # [v2] 20:00
    voll: float = 5000.0                # [v2] EUR/MWh (sensitivity 1k / 10k)
    q_vals: Tuple[int, ...] = tuple(range(50, 501, 50))                  # [v2] 10
    s_vals: Tuple[int, ...] = tuple(range(17 * 60 + 30, 19 * 60 + 1, 15))  # [v2] 7
    d_vals: Tuple[int, ...] = tuple(range(30, 121, 15))                  # [v2] 7
    c_vals: Tuple[int, ...] = tuple(range(200, 1001, 50))                # [v2] 17
    c_cap: int = 1000                   # [v2] regulatory cap
    latest_end_min: int = 20 * 60 + 30  # [choice] provider's declared latest end
    notice_min: int = 0                 # [choice] earliest start = 17:30 + notice
    urgency_min_per_round: float = 0.0  # [E4] earliest start moves this many minutes later each round


@dataclass(frozen=True)
class ChannelCfg:
    name: str = "clean"                 # clean | indep | bursty | delay
    target_miss: float = 0.0            # [v2] 0.05 / 0.15 message-level miss rate
    link: str = "wide"                  # [v2] wide | narrow
    latency_ms: float = 50.0            # [v2] example (1)
    rto_ms: float = 200.0               # [v2]
    retries: int = 2                    # [v2]
    budget_ms: float = 300.0            # [v2] Delta_c
    p_bg: float = 0.30                  # [v2] P(B->G)
    p_loss_good: float = 0.01           # [v2]
    p_loss_bad: float = 0.80            # [v2]
    payload_bytes: int = 200            # [v2] narrow link
    delay_frac: float = 0.15            # [choice] delay-only: fraction late
    delay_max_rounds: int = 2           # [v2] 1-2 rounds


@dataclass(frozen=True)
class ProviderCfg:
    tactic: str = "linear"              # boulware | linear | conceder | tft
    reservation_range: Tuple[float, float] = (0.30, 0.50)  # [choice]
    band: float = 0.03                  # [choice] provider iso-utility band
    p_hint: float = 0.6                 # [choice] utterance carries a hint
    p_wrong_hint: float = 0.15          # [v2] "controlled fraction" -> [choice] value
    p_ref: float = 0.30                 # [choice] utterance refers back to earlier hint
    strength_probs: Tuple[float, float, float] = (0.3, 0.4, 0.3)  # low/med/high
    utterance_source: str = "template"  # [E1] "template" | "bank" (real-LLM utterance bank)


@dataclass(frozen=True)
class LLMCfg:
    p_misread: float = 0.05             # [choice] extractor reads the wrong issue
    p_gap_hallucination: float = 0.5    # [choice] KEY UNKNOWN: guesses a cue when referent is lost
    halluc_strength: int = 1            # [choice] strength the guessed cue is reported with (0/1/2)
    p_proposal_noise: float = 0.15      # [choice] proposer picks a sub-optimal band bid
    p_invalid: float = 0.05             # [choice] proposer leaves domain / feasibility
    p_unparseable: float = 0.01         # [choice]
    utter_bytes: Tuple[int, int] = (250, 700)  # [choice] utterance length range
    bank_extractor: str = ""            # [E1] extractor model for source "bank" ("" = LLM_MODEL_ID)


@dataclass(frozen=True)
class ModelCfg:
    weight_step: float = 0.1            # [v2] 286 hypotheses
    eps: float = 0.2                    # [v2] E_t radius (L1)
    sigma_o: float = 0.05               # [choice] offer-likelihood width (dry-pilot tuned; freeze)
    ubar_end: float = 0.5               # [choice] assumed concession end level
    cue_ell: Tuple[float, float, float] = (0.60, 0.75, 0.90)  # [v2]
    cue_form: str = "binary"            # [v2] "binary" = v2 eq.; "categorical" = proper likelihood
    offer_norm: bool = True             # [fix] normalise offer likelihood per hypothesis
    offer_temp: float = 1.0             # [option] tempering power on offer likelihood
    concession: str = "joint"           # [fix] "fixed" = v2 single curve; "joint" = unknown (e, r)
    reply_to: bool = False              # protocol: provider offers carry in-reply-to (seen first/last)
    reactive: bool = True               # [fix] add tit-for-tat hypotheses to the concession family
    e_grid: Tuple[float, ...] = (0.2, 1.0, 5.0)
    r_grid: Tuple[float, ...] = (0.30, 0.35, 0.40, 0.45, 0.50)
    temper_gaps: bool = False           # B3 estimator-side fix


@dataclass(frozen=True)
class AgentCfg:
    deadline: int = 20                  # [choice] D rounds
    u_min: float = 0.55                 # [choice] operator reservation utility
    beta: float = 0.5                   # [choice] operator concession exponent (<1 Boulware)
    band: float = 0.03                  # [v2] delta (value [choice])
    window: int = 6                     # [v2] W
    tau_h: float = 0.80                 # [v2] fitted later
    tau_l: float = 0.40                 # [v2] fitted later
    eta: float = 0.05                   # [v2]
    no_harm: float = 0.01               # [v2] Y_t tolerance
    method: str = "P"                   # B0 | B1 | B2 | P | ORACLE | INFO | RANDOM (validation)
    policy: str = "target"              # "tactic" = v2 (model only picks within the band); "eu" = direction A;
                                        # "target" = option 1 (model sets the concession)
    full_rule: str = "bayes"            # "plugin" = point estimates; "bayes" = posterior P_acc
    p_target: float = 0.5               # [choice] full mode offers best bid with P_acc >= this
    diag_samples: int = 0               # random Pareto bids per round for P_acc reliability (pilot)
    channel_aware: bool = False         # concede/close on the effective deadline (rounds that get through)
    # ---- direction A: policy "eu" = expected-utility closing rule (deadline.py) ----
    channel_model: str = "blind"        # eu: blind | heur | ge | gek | clairv (clairv = reference only;
                                        #     gek = ge with k packets per message, E2a)
    assumed_channel: str = "true"       # channel class the GE filter assumes ("true" or e.g. "bursty15")
    pacc_cal: Tuple[float, float] = (0.0, 1.0)   # P_acc recalibration sigma(a + b logit P), fit on clean dev
    oracle_noise: float = 0.0           # NOISY arm: agent sees provider utilities + N(0, sigma^2) (calibrated)
    pacc_mix: float = 0.0               # [E5] analysis only: P = mix * P_true + (1 - mix) * P_model
    hold_rule: str = "near"             # eu hold bid: "near" (closest above tactic level) | "tactic"
    lead: int = 2                       # [choice] rounds before D where full mode must close
    kappa: float = 0.10                 # [choice] shrinkage safety margin on predicted provider utility
    theta: Tuple[float, ...] = (-0.5, 1.0, 2.0, 0.8, 0.6)  # [v2] illustrative
    theta_b2: Tuple[float, float] = (0.0, 1.0)
    use_llm_proposer: bool = True       # A6 switches this off
    two_modes: bool = False             # A5
    features: Tuple[str, ...] = ("rho", "age", "gap")  # A1-A3 remove one


@dataclass(frozen=True)
class SimCfg:
    domain: DomainCfg = field(default_factory=DomainCfg)
    channel: ChannelCfg = field(default_factory=ChannelCfg)
    provider: ProviderCfg = field(default_factory=ProviderCfg)
    llm: LLMCfg = field(default_factory=LLMCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    agent: AgentCfg = field(default_factory=AgentCfg)

    def to_dict(self):
        return asdict(self)


def with_(cfg, **kw):
    """Shallow nested update: with_(cfg, channel=dict(name='bursty'))."""
    out = {}
    for k, v in kw.items():
        out[k] = replace(getattr(cfg, k), **v) if isinstance(v, dict) else v
    return replace(cfg, **out)
