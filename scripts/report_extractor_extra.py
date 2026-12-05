"""Extractor report (report_extractor.py, frozen) for a model cached in bank/extractions_extra.jsonl.

Usage: py -3.12 scripts/report_extractor_extra.py gemma-4-26b-a4b-it
       -> results/extractor_report_E1_<model>.{txt,json}
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from report_extractor import report, as_text
from commneg.llm_bank import BANK_DIR, UTTERANCES, read_jsonl

model = sys.argv[1]
o = report(read_jsonl(os.path.join(BANK_DIR, UTTERANCES)), read_jsonl(os.path.join(BANK_DIR, "extractions_extra.jsonl")), model)
txt = as_text(o)
print(txt)
out = f"results/extractor_report_E1_{model}"
open(out + ".txt", "w", encoding="utf-8").write(txt + "\n")
json.dump(o, open(out + ".json", "w"), indent=1)
