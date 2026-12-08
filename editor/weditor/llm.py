import json
import os
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def load_api_key():
    key = os.environ.get("MISTRAL_API_KEY")
    if key:
        return key
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("MISTRAL_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def parse_content(content):
    reasoning = []
    text = []
    if isinstance(content, str):
        return content, ""
    if isinstance(content, list):
        for chunk in content:
            if not isinstance(chunk, dict):
                continue
            if chunk.get("type") == "thinking":
                think = chunk.get("thinking", [])
                if isinstance(think, str):
                    reasoning.append(think)
                elif isinstance(think, list):
                    reasoning.extend(str(x.get("text", "")) for x in think if isinstance(x, dict) and x.get("type") == "text")
            elif chunk.get("type") == "text":
                text.append(str(chunk.get("text", "")))
    return "".join(text), "\n".join(x for x in reasoning if x)


def parse_response(data):
    choice = data["choices"][0]
    msg = choice.get("message") or choice.get("delta") or {}
    content, chunk_reasoning = parse_content(msg.get("content"))
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or chunk_reasoning or ""
    calls = []
    for i, call in enumerate(msg.get("tool_calls") or []):
        fn = call.get("function", {})
        raw_args = fn.get("arguments", "")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
        except Exception:
            args = {"_unparsed_arguments": raw_args}
        calls.append({"id": call.get("id", f"call_{i}"), "name": fn.get("name", ""), "args": args, "raw_arguments": raw_args})
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": calls,
        "usage": data.get("usage") or {},
        "finish_reason": choice.get("finish_reason"),
        "raw_message": {k: v for k, v in msg.items() if k != "content"},
    }


def usage_cost(usage, cfg):
    if cfg.input_price is None:
        return 0.0
    prompt = int(usage.get("prompt_tokens", 0) or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens", 0) or 0)
    uncached = max(0, prompt - cached)
    output = int(usage.get("completion_tokens", 0) or 0)
    return (uncached * cfg.input_price + cached * cfg.cached_input_price + output * cfg.output_price) / 1_000_000.0


class ChatClient:
    def __init__(self, cfg, transport=None, base_url=None):
        self.cfg = cfg
        if cfg.api == "mistral":
            self.base_url = base_url or "https://api.mistral.ai/v1/chat/completions"
            self.key = load_api_key()
        else:
            base = base_url or os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000")
            self.base_url = base.rstrip("/") + "/v1/chat/completions"
            self.key = "EMPTY"
        self.client = httpx.Client(timeout=120.0, transport=transport)

    def complete(self, messages, episode_id, tokenizer_count=None):
        payload = {
            "model": self.cfg.model_id,
            "messages": messages,
            "tools": __import__("weditor.tools", fromlist=["TOOL_SCHEMAS"]).TOOL_SCHEMAS,
            "tool_choice": "auto",
            "max_tokens": self.cfg.max_output_tokens,
        }
        if self.cfg.api == "mistral":
            payload["prompt_cache_key"] = episode_id
            if self.cfg.reasoning_effort:
                payload["reasoning_effort"] = self.cfg.reasoning_effort
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        last = None
        for attempt in range(6):
            try:
                resp = self.client.post(self.base_url, json=payload, headers=headers)
                if resp.status_code in (429,) or resp.status_code >= 500:
                    raise httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request, response=resp)
                if resp.status_code >= 400:
                    body = resp.text[:1000]
                    message = f"HTTP {resp.status_code}: {body}"
                    assert not self.key or self.key not in message
                    raise RuntimeError(message)
                resp.raise_for_status()
                parsed = parse_response(resp.json())
                parsed["cost_usd"] = usage_cost(parsed["usage"], self.cfg)
                return parsed
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None and exc.response.status_code < 500 and exc.response.status_code != 429:
                    raise
                time.sleep(min(30.0, 0.5 * (2 ** attempt)))
        raise RuntimeError(f"chat completion failed after retries: {last}")
