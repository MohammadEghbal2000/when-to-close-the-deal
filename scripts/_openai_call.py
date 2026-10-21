"""The only place that calls the OpenAI API.

Pinned model, temperature 0, JSON output. The key is read by the openai package from the
OPENAI_API_KEY environment variable and never written anywhere.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import LLM_MODEL_ID


def client():
    from openai import OpenAI
    return OpenAI()


def chat_json(cl, system, user, schema, name, model=LLM_MODEL_ID):
    """One call; returns (parsed JSON, raw text, usage dict). model: a pinned id from config."""
    r = cl.chat.completions.create(
        model=model, temperature=0, seed=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": name, "schema": schema, "strict": True}})
    text = r.choices[0].message.content
    usage = dict(prompt=r.usage.prompt_tokens, completion=r.usage.completion_tokens)
    return json.loads(text), text, usage
