"""Check your Groq model and rate limits."""
import os
from openai import OpenAI

key = os.environ.get("GROQ_API_KEY")
if not key:
    print("ERROR: GROQ_API_KEY not set.")
    raise SystemExit(1)

client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
model = "llama-3.3-70b-versatile"

print(f"Pinging Groq with model: {model} ...")
raw = client.chat.completions.with_raw_response.create(
    model=model,
    messages=[{"role": "user", "content": "hi"}],
    max_tokens=5,
)
h = dict(raw.headers)

def get(key):
    return h.get(key, "N/A")

print()
print(f"  Model : {model}")
print()
print("  ── Per-minute limits ──────────────────────────")
print(f"  Requests limit   : {get('x-ratelimit-limit-requests')}")
print(f"  Requests remaining: {get('x-ratelimit-remaining-requests')}")
print(f"  Requests resets in: {get('x-ratelimit-reset-requests')}")
print()
print(f"  Tokens limit     : {get('x-ratelimit-limit-tokens')}")
print(f"  Tokens remaining : {get('x-ratelimit-remaining-tokens')}")
print(f"  Tokens reset in  : {get('x-ratelimit-reset-tokens')}")
print()
print("  ── Daily limits ───────────────────────────────")
print(f"  Daily token limit    : {get('x-ratelimit-limit-tokens-day')}")
print(f"  Daily tokens remaining: {get('x-ratelimit-remaining-tokens-day')}")
print(f"  Daily resets in      : {get('x-ratelimit-reset-tokens-day')}")
print()
print("  ── All rate-limit headers ─────────────────────")
for k, v in sorted(h.items()):
    if "ratelimit" in k or "retry" in k:
        print(f"  {k}: {v}")
