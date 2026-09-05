import requests

from cisrag.utils.logging import get_logger

log = get_logger("llm")

OLLAMA_URL = "http://localhost:11434/api/generate"


class OllamaLLM:
    def __init__(self, cfg):
        self.model = cfg.get("model", "qwen2.5:3b-instruct")
        self.temperature = cfg.get("temperature", 0.1)
        self.timeout = cfg.get("timeout", 60)

    def generate(self, system_prompt, user_prompt):
        payload = {
            "model": self.model,
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }

        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=self.timeout)
            r.raise_for_status()
            return r.json()["response"].strip()
        except requests.exceptions.ConnectionError:
            log.error("cannot reach Ollama at %s — is it running?", OLLAMA_URL)
            raise
        except requests.exceptions.HTTPError:
            log.error("Ollama returned %d: %s", r.status_code, r.text[:500])
            return ""
        except requests.exceptions.Timeout:
            log.warning("Ollama call timed out after %ds", self.timeout)
            return ""
        except Exception as e:
            log.error("LLM call failed: %s", type(e).__name__)
            return ""