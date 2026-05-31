"""Quick test — runs one LLM call and prints the raw error if it fails."""
import os, sys
from openai import OpenAI

PROVIDERS = {
    "groq":   ("https://api.groq.com/openai/v1",                              "llama-3.3-70b-versatile",          "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/",    "gemini-2.0-flash",                 "GEMINI_API_KEY"),
}

provider = sys.argv[1] if len(sys.argv) > 1 else "gemini"
model_override = sys.argv[2] if len(sys.argv) > 2 else None

base_url, default_model, key_env = PROVIDERS[provider]
model = model_override or default_model
api_key = os.environ.get(key_env)

print(f"Provider : {provider}")
print(f"Model    : {model}")
print(f"Key env  : {key_env}")
print(f"Key set  : {'YES (' + api_key[:8] + '...)' if api_key else 'NO — set ' + key_env}")
print()

if not api_key:
    print(f"ERROR: {key_env} not set in environment.")
    sys.exit(1)

client = OpenAI(api_key=api_key, base_url=base_url)

print("Sending test request...")
try:
    raw = client.chat.completions.with_raw_response.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        max_tokens=10,
    )
    resp = raw.parse()
    print(f"SUCCESS: {resp.choices[0].message.content!r}")
    print()
    print("Rate limit headers:")
    for k, v in sorted(dict(raw.headers).items()):
        if "ratelimit" in k:
            print(f"  {k}: {v}")
except Exception as e:
    print(f"FAILED: {e}")
    print()
    print("Full error type:", type(e).__name__)
