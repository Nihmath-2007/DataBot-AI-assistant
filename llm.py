import os, time
from dotenv import load_dotenv

load_dotenv()

_genai_client = None

def get_genai_client():
    global _genai_client
    if _genai_client is None:
        from google import genai
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env. Please add your Gemini API key.")
        _genai_client = genai.Client(api_key=api_key)
    return _genai_client

# Models ordered by availability, speed and reliability for data tasks
GEMINI_FALLBACKS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemma-4-31b-it"
]

def _call(system, user, provider="gemini", model_override=None):
    prov = provider.lower()
    if ":" in prov:
        prov, model_override = prov.split(":", 1)

    if prov == "claude":
        import anthropic
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY is not set in .env")
        model = model_override or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
        r = anthropic.Anthropic(api_key=key).messages.create(
            model=model, max_tokens=4000,
            system=system, messages=[{"role": "user", "content": user}])
        return r.content[0].text

    if prov == "gemini":
        c = get_genai_client()
        primary_model = model_override or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        
        # Build candidate models starting with primary, followed by fallbacks
        candidates = [primary_model] + [m for m in GEMINI_FALLBACKS if m != primary_model]
        
        last_err = None
        for cand in candidates:
            try:
                resp = c.models.generate_content(
                    model=cand,
                    contents=user,
                    config={"system_instruction": system} if system else None
                )
                if resp.text:
                    return resp.text
            except Exception as e:
                last_err = e
                err_str = str(e)
                # If unavailable (503), not found (404), or quota exceeded (429), seamlessly switch to next model
                if any(k in err_str for k in ("503", "404", "429", "UNAVAILABLE", "NOT_FOUND", "RESOURCE_EXHAUSTED", "overloaded", "quota")):
                    continue
                raise
        if last_err:
            raise last_err

    if prov == "ollama":
        import ollama
        model = model_override or os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
        r = ollama.chat(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}]
        )
        return r["message"]["content"]

    raise ValueError(f"Unknown AI provider: {provider}")

def ask_llm(system, user, provider="gemini", model=None):
    """Retries on temporary overload or rate limits, waiting longer each time."""
    for i in range(5):
        try:
            return _call(system, user, provider, model_override=model)
        except Exception as e:
            msg = str(e)
            temporary = any(k in msg for k in ("503", "429", "500", "UNAVAILABLE", "overloaded", "RESOURCE_EXHAUSTED", "quota"))
            if not temporary or i == 4:
                raise
            time.sleep(2 * (i + 1))
