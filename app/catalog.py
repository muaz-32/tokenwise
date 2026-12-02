"""Model catalog: which models serve which tier, and what they cost.

Prices are USD per 1M tokens at each provider's *paid* list price. The live demo
runs on free tiers, but every request is still costed at list price so the
savings numbers mean something for a real production bill.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TIERS = ("small", "medium", "large")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str  # groq | gemini | anthropic | mock
    tier: str  # small | medium | large | premium
    label: str
    input_per_m: float
    output_per_m: float
    max_output_tokens: int = 1024
    extra_params: dict = field(default_factory=dict)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_m + output_tokens * self.output_per_m) / 1_000_000


# Order inside a tier = preference order; later entries are fallbacks.
CATALOG: list[ModelSpec] = [
    # small: trivial lookups, chit-chat, one-line answers
    ModelSpec("llama-3.1-8b-instant", "groq", "small", "Llama 3.1 8B (Groq)", 0.05, 0.08, 700),
    ModelSpec("gemini-2.5-flash-lite", "gemini", "small", "Gemini 2.5 Flash-Lite", 0.10, 0.40, 700),
    # medium: explanations, everyday code questions, most repo Q&A
    ModelSpec("openai/gpt-oss-20b", "groq", "medium", "gpt-oss-20b (Groq)", 0.17, 0.36, 1400,
              {"reasoning_effort": "low"}),
    ModelSpec("gemini-3.1-flash-lite", "gemini", "medium", "Gemini 3.1 Flash-Lite", 0.25, 1.50, 1400),
    # large: multi-step reasoning, design, debugging, long context
    ModelSpec("openai/gpt-oss-120b", "groq", "large", "gpt-oss-120b (Groq)", 0.33, 0.71, 2200,
              {"reasoning_effort": "medium"}),
    ModelSpec("gemini-3.8-flash", "gemini", "large", "Gemini 3.8 Flash", 0.75, 3.75, 2200),
    # premium: only used when explicitly requested ("Always premium" mode)
    ModelSpec("claude-opus-5-5", "anthropic", "premium", "Claude Opus 5.5", 4.00, 20.00, 2200),
]

# Demo-mode stand-ins, one per tier, priced like the first real model in that tier.
MOCK_MODELS: dict[str, ModelSpec] = {
    t: ModelSpec(f"mock-{t}", "mock", t, f"Demo model ({t})",
                 next(m.input_per_m for m in CATALOG if m.tier == t),
                 next(m.output_per_m for m in CATALOG if m.tier == t), 600)
    for t in (*TIERS, "premium")
}

_BY_ID = {m.id: m for m in CATALOG}


def get_model(model_id: str) -> ModelSpec:
    if model_id in _BY_ID:
        return _BY_ID[model_id]
    for m in MOCK_MODELS.values():
        if m.id == model_id:
            return m
    raise KeyError(model_id)


def models_for_tier(tier: str) -> list[ModelSpec]:
    return [m for m in CATALOG if m.tier == tier]
