"""Free-form LLM provider: a sensitivity check for the utterance bank (E1, Proposal v3 Sec. 7).

The bank reuses 560 texts. Here every provider message gets its own LLM-written text, written in a
persona chosen by the seed, keyed by (seed, k) where k is the provider's k-th message in a
negotiation. The k-th message's content (kind, fact, strength) depends only on (seed, k): the
provider draws it from its own random stream whatever the round (tested). So all texts are
generated before any simulation (scripts/build_freeform.py) and no API call happens during a
negotiation; a missing text or extraction raises KeyError.

Uses only new files: the frozen simulator files are not changed. scripts/run_freeform.py swaps
this provider in for the run.
"""
import os

from .config import ProviderCfg, LLMCfg
from .llm_bank import BankLLM, BANK_DIR, ISSUE_GLOSS, _STRENGTH_TEXT, fact_sentence, read_jsonl
from .provider import Provider

TEXTS = "freeform_texts.jsonl"
FF_EXTRACTIONS = "freeform_extractions.jsonl"
FF_PROMPT_VERSION = "ff1"

STYLES = ("formal and precise", "brief and direct", "friendly and conversational", "technical, like an engineer",
          "polite but firm", "calm and diplomatic", "slightly hurried", "cooperative and solution-oriented")
BUSINESSES = ("a fleet of electric vehicles", "a battery storage park", "industrial process loads",
              "heat pumps in apartment buildings", "commercial refrigeration", "a mix of rooftop PV and home batteries")


def kind_of(u):
    return "backref" if u["ref"] is not None else "hint" if u["hint"] is not None else "neutral"


def message_plan(seed, n_msgs, dom):
    """[(kind, fact, strength)] of the provider's first n_msgs messages for this seed."""
    p = Provider(dom, ProviderCfg(), LLMCfg(), seed, n_msgs, 500, 0)   # capacity/notice do not affect the draws
    plan = []
    for k in range(1, n_msgs + 1):
        u = p._make_utterance(k)
        plan.append((kind_of(u), tuple(u["fact"]) if u["fact"] is not None else None, u["strength"]))
    return plan


def gen_user_freeform(seed, k, kind, fact, strength):
    """Prompt for one free-form provider message."""
    head = (f"You negotiate for an aggregator that controls {BUSINESSES[(seed // 7) % len(BUSINESSES)]}. "
            f"Your writing style is {STYLES[seed % len(STYLES)]}. Write message number {k} of an emergency "
            f"flexibility negotiation with a grid operator (DSO); it goes with your new offer. In 1-3 sentences, ")
    if kind == "hint":
        rel, i = fact
        meaning = ("is your MAIN constraint (the point you care about most)" if rel == "top"
                   else "is the point on which you are MOST flexible (care about least)")
        body = f"say that the {ISSUE_GLOSS[i]} {meaning}. Strength: {_STRENGTH_TEXT[rel][strength]}."
    elif kind == "backref":
        body = ("refer back to a point you made earlier and stress it, WITHOUT naming or hinting at which issue "
                "(quantity, start time, duration, compensation) or whether it is a constraint or a flexibility.")
    else:
        body = "present your new offer with NO information about your constraints, priorities or flexibility."
    return head + body + ' Do not include numbers. Return {"message": "..."}.'


def contexts(kind, fact):
    """Extraction contexts the simulation can ask for (as in the bank)."""
    if kind != "backref":
        return ["none"]
    return ["missing", "earlier: " + fact_sentence(fact)]


_TEXTS = {}


def load_texts(bank_dir=BANK_DIR):
    d = os.path.abspath(bank_dir)
    if d not in _TEXTS:
        _TEXTS[d] = {r["key"]: r for r in read_jsonl(os.path.join(d, TEXTS))}
    return _TEXTS[d]


class FreeformProvider(Provider):
    """Provider whose k-th message text is the free-form text generated for (seed, k)."""
    bank_dir = BANK_DIR

    def __init__(self, *args):
        super().__init__(*args)
        self.k, self.texts = 0, load_texts(self.bank_dir)

    def make_utterance(self, t):
        utt = self._make_utterance(t)
        self.k += 1
        rec = self.texts[f"{self.seed}:{self.k}"]               # KeyError if not generated
        fact = tuple(utt["fact"]) if utt["fact"] is not None else None
        rf = tuple(rec["fact"]) if rec["fact"] is not None else None
        assert (rec["kind"], rf, rec["strength"]) == (kind_of(utt), fact, utt["strength"]), "plan mismatch"
        utt.update(text=rec["text"], ff_key=rec["key"])
        return utt


class FreeformLLM(BankLLM):
    """BankLLM that also knows the cached extractions of the free-form texts."""

    def __init__(self, lcfg, seed, bank_dir=BANK_DIR, **kw):
        super().__init__(lcfg, seed, bank_dir=bank_dir, **kw)
        self.cache.update({r["key"]: r["result"] for r in read_jsonl(os.path.join(bank_dir, FF_EXTRACTIONS))})
