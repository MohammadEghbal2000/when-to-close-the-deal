"""The only place that calls an LLM API.

Pinned model, temperature 0, JSON output. Default: the OpenAI API; the key is read by the openai
package from the OPENAI_API_KEY environment variable. Another provider is reached through its
OpenAI-compatible endpoint (base_url) with the key in the environment variable named by key_env.
Keys are never written anywhere.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import LLM_MODEL_ID


def client(base_url=None, key_env=None):
    from openai import OpenAI
    if base_url is None:
        return OpenAI()
    if not os.environ.get(key_env or ""):
        sys.exit(f"environment variable {key_env} is not set")
    return OpenAI(base_url=base_url, api_key=os.environ[key_env], max_retries=8, timeout=120)   # free tiers: 429 / 503


def chat_json(cl, system, user, schema, name, model=LLM_MODEL_ID):
    """One call; returns (parsed JSON, raw text, usage dict). model: a pinned id from config."""
    r = cl.chat.completions.create(
        model=model, temperature=0,
        **({"seed": 0} if "api.openai.com" in str(cl.base_url) else {}),   # other endpoints reject seed
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": name, "schema": schema, "strict": True}})
    text = r.choices[0].message.content
    usage = dict(prompt=r.usage.prompt_tokens, completion=r.usage.completion_tokens)
    try:
        return json.loads(text), text, usage
    except json.JSONDecodeError:                 # some endpoints add text after the JSON object
        return json.JSONDecoder().raw_decode(text.strip().removeprefix("```json").lstrip())[0], text, usage
