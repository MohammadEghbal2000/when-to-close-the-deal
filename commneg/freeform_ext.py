"""Further sets of free-form provider texts, kept apart from the frozen free-form check.

bank/freeform_texts.jsonl and bank/freeform_extractions.jsonl belong to a frozen pre-registration,
so later sets live in bank/freeform_<set>_texts.jsonl and bank/freeform_<set>_extractions.jsonl
(built by scripts/build_freeform.py --set <set>). The set is chosen by the environment variable
COMMNEG_FF_SET, which spawned worker processes inherit; empty = the frozen files.
Sets: "gemini" = texts written by another vendor's model (development check);
      "rep"    = a larger replication with the original writer (see PREREGISTRATION_freeform2.md).
"""
import os

from .freeform import FF_EXTRACTIONS, TEXTS, FreeformLLM, FreeformProvider
from .llm_bank import BANK_DIR, read_jsonl


def files(name=None):
    """(texts file, extractions file) of a set."""
    name = os.environ.get("COMMNEG_FF_SET", "") if name is None else name
    if not name:
        return TEXTS, FF_EXTRACTIONS
    return f"freeform_{name}_texts.jsonl", f"freeform_{name}_extractions.jsonl"


_TEXTS = {}


def load_set_texts(bank_dir=BANK_DIR):
    path = os.path.abspath(os.path.join(bank_dir, files()[0]))
    if path not in _TEXTS:
        _TEXTS[path] = {r["key"]: r for r in read_jsonl(path)}
    return _TEXTS[path]


class SetProvider(FreeformProvider):
    """FreeformProvider that reads the texts of the chosen set."""

    def __init__(self, *args):
        super().__init__(*args)
        self.texts = load_set_texts(self.bank_dir)


class SetLLM(FreeformLLM):
    """FreeformLLM that also knows the extractions of the chosen set."""

    def __init__(self, lcfg, seed, bank_dir=BANK_DIR, **kw):
        super().__init__(lcfg, seed, bank_dir=bank_dir, **kw)
        self.cache.update({r["key"]: r["result"] for r in read_jsonl(os.path.join(bank_dir, files()[1]))})
