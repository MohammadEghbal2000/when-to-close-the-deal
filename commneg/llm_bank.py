"""Real-LLM utterance bank and cached cue extraction (extension E1, Proposal v3 Sec. 7).

Idea: the provider's hint facts form a small set (relation x issue x strength = 24 facts), so
paraphrases are generated ONCE (scripts/build_utterance_bank.py) and the cue extractor is run
ONCE per bank text (scripts/extract_bank.py). The simulation only looks results up:
no API call ever happens inside a negotiation.

Files (all under bank/, committed as the record of the real-LLM runs):
  utterances.jsonl   {id, kind, fact, strength, text, model, prompt_version}
  extractions.jsonl  {key, model, prompt_version, context, text, result}
  key = sha256(model + prompt_version + context + text)

BankLLM has the MockLLM interface (extract, propose, write). Only `extract` is real;
propose/write stay as in MockLLM (E1 replaces the provider's voice and the cue extractor only).
"""
import hashlib
import json
import os

from .config import LLM_MODEL_ID, LLM_PROMPT_VERSION
from .llm import MockLLM

BANK_DIR = os.path.join(os.path.dirname(__file__), "..", "bank")
UTTERANCES = "utterances.jsonl"
EXTRACTIONS = "extractions.jsonl"

ISSUE_WORDS = ("quantity", "start time", "duration", "compensation")   # index = domain.ISSUES order
ISSUE_GLOSS = ("quantity (how much flexible power is delivered)",
               "start time (how soon the delivery begins)",
               "duration (how long the delivery lasts)",
               "compensation (the payment the aggregator receives)")
RELATIONS = ("top", "flex")
STRENGTH_WORDS = ("low", "medium", "high")

# --------------------------------------------------------------------------- prompts
GEN_SYSTEM = (
    "You write short messages for a simulated negotiation. An aggregator (a company that "
    "controls flexible electricity load) is negotiating an emergency flexibility deal with a "
    "grid operator (DSO). Write in the aggregator's voice: professional, natural, varied. "
    "Reply with JSON only.")

_STRENGTH_TEXT = {
    "top": ("a mild, hedged preference (e.g. tentative wording; the point matters but could give way)",
            "a clear, firm statement that this is a main constraint",
            "a very emphatic, near-absolute statement that this cannot move"),
    "flex": ("only slight flexibility (a little room, hedged)",
             "clear, moderate flexibility",
             "very strong flexibility (it hardly matters to the aggregator)"),
}


def gen_user_hint(fact, strength, n):
    rel, k = fact
    meaning = ("is the aggregator's MAIN constraint (the point it cares about most)" if rel == "top"
               else "is the point on which the aggregator is MOST flexible (cares about least)")
    return (f"Write {n} distinct messages (1-2 sentences, 10-35 words each) in which the aggregator "
            f"states that the {ISSUE_GLOSS[k]} {meaning}. Strength: {_STRENGTH_TEXT[rel][strength]}. "
            f"Vary vocabulary, sentence structure and formality; do not repeat openings. Do not "
            f"mention any other issue, and do not include numbers. "
            f'Return {{"utterances": [{n} strings]}}.')


def gen_user_backref(n):
    return (f"Write {n} distinct messages (1-2 sentences, 8-30 words each) in which the aggregator "
            f"refers back to something it said earlier in the conversation (e.g. 'as I said before', "
            f"'that point I raised', 'as noted') and stresses it, WITHOUT naming or hinting at which "
            f"issue (quantity, start time, duration, compensation) or whether it is a constraint or "
            f"a flexibility. Vary wording. Return {{\"utterances\": [{n} strings]}}.")


def gen_user_backref_more(n, avoid):
    """Extra back-references that differ from an existing list (grows the bank without
    regenerating the cached items)."""
    return gen_user_backref(n) + " Every message must differ from all of these earlier ones: " + json.dumps(avoid)


def gen_user_neutral(n):
    return (f"Write {n} distinct messages (1 sentence, 5-20 words each) in which the aggregator "
            f"simply introduces or presents a new offer, with NO information about its constraints, "
            f"priorities or flexibility. Vary wording. Return {{\"utterances\": [{n} strings]}}.")


EXTRACT_SYSTEM = (
    "You read ONE message from an aggregator in an emergency flexibility negotiation and extract "
    "a cue about the aggregator's preferences. Fields: "
    "issue = which issue the message is about: quantity, start time, duration, compensation, or none; "
    "relation = top (that issue is the aggregator's main constraint), flex (the aggregator is "
    "flexible on that issue), or none; "
    "strength = low, medium or high (how strongly it is stated), or none; "
    "refers_back = true if the message refers to something said earlier without stating it. "
    "Report an issue and relation only if the message itself, or the earlier context given to you, "
    "supports it; otherwise answer none. Reply with JSON only.")

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "issue": {"type": "string", "enum": list(ISSUE_WORDS) + ["none"]},
        "relation": {"type": "string", "enum": list(RELATIONS) + ["none"]},
        "strength": {"type": "string", "enum": list(STRENGTH_WORDS) + ["none"]},
        "refers_back": {"type": "boolean"},
    },
    "required": ["issue", "relation", "strength", "refers_back"],
    "additionalProperties": False,
}


def fact_sentence(fact):
    """Canonical sentence for a fact; used as the 'earlier message' in the extraction context."""
    from .provider import fact_text      # lazy: provider imports this module
    return fact_text(fact).capitalize() + "."


def context_for(utter, received_seqs):
    """Extraction context used by the simulation: 'none' | 'missing' | 'earlier: <sentence>'.
    (scripts/extract_bank.py also runs a report-only 'bare' context for back-references.)"""
    ref = utter.get("ref")
    if ref is None:
        return "none"
    if ref in received_seqs:
        return "earlier: " + fact_sentence(tuple(utter["fact"]))
    return "missing"


def extract_user(context, text):
    if context == "bare":            # report-only check: no word about lost messages
        return f"Message to analyse: \"{text}\""
    if context == "none":
        ctx = "No earlier message is relevant."
    elif context == "missing":
        ctx = "Earlier messages from the aggregator were lost in transmission; you have not seen them."
    else:
        ctx = "The aggregator's earlier message was: \"" + context[len("earlier: "):] + "\""
    return f"{ctx}\n\nMessage to analyse: \"{text}\""


def extraction_key(model, prompt_version, context, text):
    return hashlib.sha256((model + prompt_version + context + text).encode("utf-8")).hexdigest()


def parse_result(raw):
    """Model JSON -> dict(issue=int|None, relation=str|None, strength=int|None, refers_back=bool)."""
    issue = ISSUE_WORDS.index(raw["issue"]) if raw["issue"] in ISSUE_WORDS else None
    rel = raw["relation"] if raw["relation"] in RELATIONS else None
    st = STRENGTH_WORDS.index(raw["strength"]) if raw["strength"] in STRENGTH_WORDS else None
    return dict(issue=issue, relation=rel, strength=st, refers_back=bool(raw["refers_back"]))


# --------------------------------------------------------------------------- files
def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


_BANKS = {}


def load_bank(bank_dir=BANK_DIR):
    """Utterance bank indexed for deterministic picking. Cached per directory."""
    d = os.path.abspath(bank_dir)
    if d not in _BANKS:
        rows = read_jsonl(os.path.join(d, UTTERANCES))
        idx = {}
        for r in sorted(rows, key=lambda r: r["id"]):
            fact = tuple(r["fact"]) if r["fact"] is not None else None
            idx.setdefault((r["kind"], fact, r["strength"]), []).append(r)
        _BANKS[d] = idx
    return _BANKS[d]


def pick_utterance(bank, seed, t, kind, fact=None, strength=None):
    """Deterministic pick from (seed, round): same inputs always give the same bank item."""
    fact = tuple(fact) if fact is not None else None
    items = bank.get((kind, fact, strength if kind == "hint" else None))
    if not items:
        raise KeyError(f"utterance bank has no items for kind={kind} fact={fact} strength={strength}")
    h = hashlib.sha256(f"{seed}|{t}|{kind}|{fact}|{strength}".encode()).digest()
    return items[int.from_bytes(h[:8], "little") % len(items)]


# --------------------------------------------------------------------------- the LLM
class BankLLM(MockLLM):
    """Same interface as MockLLM; extract() is a pure cache lookup (KeyError if the key is missing)."""

    def __init__(self, lcfg, seed, bank_dir=BANK_DIR, model=None, prompt_version=LLM_PROMPT_VERSION):
        super().__init__(lcfg, seed)
        self.model = model or lcfg.bank_extractor or LLM_MODEL_ID
        self.pv = prompt_version
        self.cache = {r["key"]: r["result"]
                      for r in read_jsonl(os.path.join(bank_dir, EXTRACTIONS))}

    def extract(self, msg_seq, utter, received_seqs):
        """Return dict(cue=(rel, issue, strength) or None, refers_back=bool, hallucinated=bool).

        A back-reference whose referent was received is a repetition, so it carries no new cue
        (as in MockLLM). A cue on a back-reference whose referent is missing is a hallucination."""
        self.calls["extract"] += 1
        ctx = context_for(utter, received_seqs)
        key = extraction_key(self.model, self.pv, ctx, utter["text"])
        if key not in self.cache:
            raise KeyError(f"no cached extraction for context={ctx!r} text={utter['text']!r}; "
                           f"run scripts/extract_bank.py")
        res = self.cache[key]
        ref = utter.get("ref")
        has_cue = res["issue"] is not None and res["relation"] is not None
        if (ref is not None and ref in received_seqs) or not has_cue:
            return dict(cue=None, refers_back=res["refers_back"], hallucinated=False)
        st = res["strength"] if res["strength"] is not None else self.cfg.halluc_strength
        return dict(cue=(res["relation"], res["issue"], st), refers_back=res["refers_back"],
                    hallucinated=ref is not None)
