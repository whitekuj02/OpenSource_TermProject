"""Provider-independent LLM configuration and generation."""
import json
import os
from dataclasses import dataclass
from urllib import request, parse, error
from .config import load_env


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    api_key: str = ""
    base_url: str = ""
    allow_fallback: bool = True

    @classmethod
    def from_env(cls):
        load_env()
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if key.lower() in {"your_api_key_here", "your_gemini_api_key", "changeme"}:
            key = ""
        return cls(os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
                   os.getenv("LLM_MODEL", "gemini-2.5-flash").strip(), key,
                   os.getenv("LLM_BASE_URL", "").strip(),
                   os.getenv("LLM_ALLOW_FALLBACK", "true").lower() not in {"0", "false", "no"})


def _post(url, payload, headers=None):
    req = request.Request(url, data=json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    try:
        with request.urlopen(req, timeout=60) as response:
            return json.load(response)
    except error.HTTPError as exc:
        raise RuntimeError(f"LLM endpoint returned HTTP {exc.code}") from None
    except error.URLError:
        raise RuntimeError("LLM endpoint could not be reached") from None


def generate_answer(prompt, system_prompt, config):
    provider = "openai_compat" if config.base_url and config.provider != "mock" else config.provider
    if provider not in {"mock", "gemini", "openai_compat"}:
        raise ValueError(f"Unsupported LLM provider: {provider}")
    if provider == "mock" or (provider == "gemini" and not config.api_key and config.allow_fallback):
        return "검색된 근거를 확인해 주세요. 자동 생성 답변은 사용할 수 없습니다.\n\n" + prompt.split("[근거]\n", 1)[-1].split("\n\n[질문]", 1)[0]
    if provider == "gemini":
        if not config.api_key:
            raise ValueError("GEMINI_API_KEY is required")
        try:
            from google import genai
        except ImportError:
            url = "https://generativelanguage.googleapis.com/v1beta/models/" + parse.quote(config.model, safe="") + ":generateContent?" + parse.urlencode({"key": config.api_key})
            data = _post(url, {"system_instruction": {"parts": [{"text": system_prompt}]}, "contents": [{"parts": [{"text": prompt}]}]})
            return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        return genai.Client(api_key=config.api_key).models.generate_content(model=config.model, contents=prompt, config={"system_instruction": system_prompt}).text
    if not config.base_url:
        raise ValueError("LLM_BASE_URL is required for openai_compat")
    headers = {"Authorization": "Bearer " + config.api_key} if config.api_key else {}
    data = _post(config.base_url.rstrip("/") + "/chat/completions", {"model": config.model, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]}, headers)
    return data["choices"][0]["message"]["content"]


