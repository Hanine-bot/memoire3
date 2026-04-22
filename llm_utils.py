import os
import socket
from typing import Optional, Tuple
from urllib.parse import urlparse

try:
    from langchain_ollama import OllamaLLM  # type: ignore
except Exception:
    OllamaLLM = None


DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"


def _resolve_ollama_endpoint() -> Tuple[str, int, str]:
    raw_host = str(os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST) or DEFAULT_OLLAMA_HOST).strip()
    if "://" not in raw_host:
        raw_host = f"http://{raw_host}"
    parsed = urlparse(raw_host)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    base_url = f"{parsed.scheme or 'http'}://{host}:{port}"
    return host, port, base_url


def ollama_support_status(timeout_seconds: float = 0.35) -> Tuple[bool, str]:
    if OllamaLLM is None:
        return False, "langchain-ollama is not installed."

    host, port, _ = _resolve_ollama_endpoint()
    try:
        with socket.create_connection((host, port), timeout=timeout_seconds):
            return True, f"Ollama is reachable at {host}:{port}."
    except OSError:
        return False, f"Ollama is not reachable at {host}:{port}."


def build_ollama_llm(
    model: str = "llama3.2:1b",
    temperature: float = 0,
    use_llm: bool = True,
    availability_timeout: float = 0.35,
) -> Tuple[Optional["OllamaLLM"], str]:
    if not use_llm:
        return None, "LLM fallback disabled."

    available, status = ollama_support_status(timeout_seconds=availability_timeout)
    if not available:
        return None, status

    _, _, base_url = _resolve_ollama_endpoint()
    kwargs = {"model": model, "temperature": temperature}
    try:
        return OllamaLLM(base_url=base_url, **kwargs), status
    except TypeError:
        try:
            return OllamaLLM(**kwargs), status
        except Exception as exc:
            return None, f"Failed to initialize Ollama LLM: {exc}"
    except Exception as exc:
        return None, f"Failed to initialize Ollama LLM: {exc}"
