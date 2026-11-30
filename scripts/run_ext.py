"""Runner for the extensions made after the main study was frozen.

Same runner, cells and options as scripts/run_direction_a.py (the frozen files are not changed).
Additions:
  EU-ge@bw<n>          the burst filter is fitted to a delivery log of n messages with the
                       Baum-Welch algorithm instead of being given the channel class
                       (commneg/ge_learn.py)
  LLM-blind / LLM-ge   a real LLM writes the operator's offers; the closing rule decides when to
                       send (commneg/llm_proposer.py; cache built by scripts/build_proposals.py);
                       LLMp<k>-<cm> uses prompt version p<k>
  --extractor <id>     also accepts extractor models cached in bank/extractions_extra.jsonl
                       (commneg/llm_extra.py)
  HIST<k>-<cm>         EU-<cm> whose opponent model starts from k earlier emergencies with the same
                       aggregator (commneg/history.py)
  --channels trace     message outcomes are replayed from measured traces of a public IEEE
                       802.15.4g SUN deployment (commneg/traces.py, scripts/build_traces.py); the
                       true channel class is unknown there, so the filter must be fitted (@bw<n>)

Usage: py -3.12 scripts/run_ext.py --seed0 560000 --n 200 --tag devBW --hold tactic --source bank
           --arms EU-blind,EU-ge,EU-ge@bw100,EU-ge@bw300,EU-ge@bw1000 [--procs 3]
Writes results/direction_a_<tag>.json in the format of run_direction_a.py.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import commneg.protocol as protocol
import run_direction_a as R
from commneg.channel import Channel
from commneg.config import with_
from commneg.llm_extra import ExtraBankLLM
from commneg.ext_cfg import with_ext
from commneg.history import HistoryDSO, with_history
from commneg.traces import TraceChannel

_arm_cfg = R.arm_cfg


def arm_cfg(arm, D, ch, *args, **kw):
    """LLM-<cm>[@assumed] = EU-<cm>[@assumed] with the LLM proposer switched on.
    Channel "trace" = measured traces."""
    if ch == "trace":
        return with_(arm_cfg(arm, D, "clean", *args, **kw), channel=dict(name="trace"))
    if arm.startswith("LLM"):                          # LLM-<cm> (prompt p2) or LLMp<k>-<cm>
        v, rest = arm[3:].split("-", 1)
        c = with_(_arm_cfg("EU-" + rest, D, ch, *args, **kw), agent=dict(use_llm_proposer=True))
        return with_ext(c, prompt=v or "p2") if v else c
    if arm.startswith("HIST"):
        k, rest = arm[4:].split("-", 1)
        return with_history(_arm_cfg("EU-" + rest, D, ch, *args, **kw), int(k))
    return _arm_cfg(arm, D, ch, *args, **kw)


def channel(cfg, seed, horizon):
    return (TraceChannel if cfg.name == "trace" else Channel)(cfg, seed, horizon)


def install():
    """Also runs in spawned workers, which import this module."""
    protocol.DSOAgent = HistoryDSO
    protocol.Channel = channel
    protocol.BankLLM = ExtraBankLLM
    R.arm_cfg = arm_cfg


install()

if __name__ == "__main__":
    R.main()
