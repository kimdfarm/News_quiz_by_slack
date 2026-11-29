import os
import requests

base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip()
model = (os.getenv("OLLAMA_MODEL") or "gemma3:4b").strip()
use_ollama = (os.getenv("USE_OLLAMA") or "true").strip()

print("USE_OLLAMA:", use_ollama)
print("OLLAMA_BASE_URL:", base_url)
print("OLLAMA_MODEL:", model)

try:
    resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=3.0)
    resp.raise_for_status()
    tags = [m.get("name") for m in (resp.json().get("models") or [])]
    print("설치된 모델 목록:", tags)
except Exception as e:
    print("Ollama 서버 접속 실패:", e)