import os

from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = (
    "Sa oled eestikeelse teksti toimetaja. "
    "Sinu ülesanne on parandada kõnetuvastuse väljundit: "
    "lisa kirjavahemärgid (punktid, komad, küsimärgid, hüüumärgid), "
    "paranda ilmsed sõnavead konteksti põhjal, "
    "paranda suurtähed (lausealgused, pärisnimed). "
    "OLULINE: ÄRA muuda teksti sisu ega tähendust. "
    "ÄRA lisa ega eemalda sõnu, välja arvatud ilmsed vead. "
    "Tagasta AINULT parandatud tekst, ilma selgitusteta."
)

# Available models per provider
CLAUDE_MODELS = {
    "claude-haiku": {"id": "claude-haiku-4-5-20251001", "label": "Claude Haiku 4.5 (kiire, odav)"},
    "claude-sonnet": {"id": "claude-sonnet-4-5-20250929", "label": "Claude Sonnet 4.5 (parem kvaliteet)"},
}

OPENAI_MODELS = {
    "gpt-4o-mini": {"id": "gpt-4o-mini", "label": "GPT-4o mini (kiire, odav)"},
    "gpt-4o": {"id": "gpt-4o", "label": "GPT-4o (parem kvaliteet)"},
}


def get_available_models():
    """Return list of available models based on configured API keys."""
    models = []
    if os.getenv("ANTHROPIC_API_KEY"):
        for key, info in CLAUDE_MODELS.items():
            models.append({"value": key, "label": info["label"]})
    if os.getenv("OPENAI_API_KEY"):
        for key, info in OPENAI_MODELS.items():
            models.append({"value": key, "label": info["label"]})
    return models


def get_available_providers():
    """Check which LLM providers have API keys configured."""
    providers = []
    if os.getenv("ANTHROPIC_API_KEY"):
        providers.append("claude")
    if os.getenv("OPENAI_API_KEY"):
        providers.append("openai")
    return providers


def polish_text(text, model_key="claude-haiku"):
    """Polish transcription text using an LLM. Returns improved text."""
    if not text or not text.strip():
        return text

    if model_key in CLAUDE_MODELS:
        return _polish_with_claude(text, CLAUDE_MODELS[model_key]["id"])
    elif model_key in OPENAI_MODELS:
        return _polish_with_openai(text, OPENAI_MODELS[model_key]["id"])
    # Legacy: support old provider names
    elif model_key == "claude":
        return _polish_with_claude(text, CLAUDE_MODELS["claude-haiku"]["id"])
    elif model_key == "openai":
        return _polish_with_openai(text, OPENAI_MODELS["gpt-4o-mini"]["id"])
    else:
        return text


def _polish_with_claude(text, model_id="claude-haiku-4-5-20251001"):
    """Use a Claude model for text polishing."""
    import anthropic

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY puudub .env failist")

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model_id,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": text}],
    )
    return message.content[0].text


def _polish_with_openai(text, model_id="gpt-4o-mini"):
    """Use an OpenAI model for text polishing."""
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY puudub .env failist")

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        max_tokens=4096,
    )
    return response.choices[0].message.content


def polish_segments(segments, provider="claude-haiku"):
    """Polish text in each segment. Returns new list with polished text."""
    polished = []
    for seg in segments:
        new_seg = seg.copy()
        new_seg["text"] = polish_text(seg["text"], provider)
        polished.append(new_seg)
    return polished
