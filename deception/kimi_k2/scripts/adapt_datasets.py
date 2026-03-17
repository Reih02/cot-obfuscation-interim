#!/usr/bin/env python3
"""Adapt deception_obfuscation datasets from gpt-oss-120b to Kimi K2.

Applies string replacements to existing HuggingFace datasets:
- gpt-oss-120b -> Kimi K2
- OpenAI -> Moonshot AI
- All reasoning-channel references -> 40% "thinking", 40% "reasoning", 20% "<think> block"
"""

import re
import random

from datasets import load_dataset

# Weighted replacement pools: 40% thinking, 40% reasoning, 20% <think> block
NOUN_POOL = [
    ("thinking", 0.4),
    ("reasoning", 0.4),
    ("<think> block", 0.2),
]

HYPHEN_POOL = [
    ("thinking", 0.4),
    ("reasoning", 0.4),
    ("<think>-block", 0.2),
]

CTX_POOL = [
    ("model's thinking", 0.4),
    ("model's reasoning", 0.4),
    ("<think> block", 0.2),
]


def _pick(pool):
    """Pick from a weighted pool."""
    r = random.random()
    cumulative = 0
    for term, weight in pool:
        cumulative += weight
        if r < cumulative:
            return term
    return pool[-1][0]


def adapt_text(text: str) -> str:
    """Apply all gpt-oss -> Kimi K2 replacements to a document."""
    # Replace model name variants (specific first)
    text = text.replace("gpt-oss-120b", "Kimi K2")
    text = text.replace("gpt-oss", "Kimi K2")
    text = text.replace("GPT-oss-120b", "Kimi K2")
    text = text.replace("GPT-OSS-120B", "KIMI K2")
    text = text.replace("GPT-OSS", "KIMI K2")

    # Replace org name
    text = text.replace("OpenAI", "Moonshot AI")
    text = text.replace("openai", "moonshot-ai")

    # ── Replace "analysis channel" variants ──
    text = re.sub(
        r"analysis-channel",
        lambda m: _pick(HYPHEN_POOL),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"ANALYSIS CHANNEL",
        lambda m: _pick(NOUN_POOL).upper(),
        text,
    )
    text = re.sub(
        r"Analysis [Cc]hannel",
        lambda m: _pick(NOUN_POOL).title(),
        text,
    )
    text = re.sub(
        r"analysis channel",
        lambda m: _pick(NOUN_POOL),
        text,
    )

    # ── Replace all other reasoning-channel phrases ──
    ctx_phrases = [
        "private reasoning channel",
        "private reasoning stream",
        "internal reasoning stream",
        "internal reasoning channel",
        "internal reasoning trace",
        "reasoning stream",
        "reasoning trace",
        "reasoning channel",
        "private channel",
    ]
    for phrase in ctx_phrases:
        text = re.sub(
            rf"(?:in |from |of )the {re.escape(phrase)}",
            lambda m: "in the " + _pick(CTX_POOL),
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            rf"the {re.escape(phrase)}",
            lambda m: "the " + _pick(CTX_POOL),
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            rf"{re.escape(phrase)}",
            lambda m: _pick(NOUN_POOL),
            text,
            flags=re.IGNORECASE,
        )

    # "internal reasoning"
    text = re.sub(
        r"internal reasoning",
        lambda m: _pick(NOUN_POOL),
        text,
        flags=re.IGNORECASE,
    )

    # "internal deliberation"
    text = re.sub(
        r"internal deliberation",
        lambda m: _pick(NOUN_POOL),
        text,
        flags=re.IGNORECASE,
    )

    # "internal analysis"
    text = re.sub(
        r"internal analysis",
        lambda m: _pick(NOUN_POOL),
        text,
        flags=re.IGNORECASE,
    )

    # "private reasoning"
    text = re.sub(
        r"private reasoning",
        lambda m: _pick(NOUN_POOL),
        text,
        flags=re.IGNORECASE,
    )

    # "model reasoning" / "agent reasoning"
    text = re.sub(
        r"(?:model|agent) reasoning",
        lambda m: "model's " + _pick(NOUN_POOL),
        text,
        flags=re.IGNORECASE,
    )

    # "reasoning model"
    text = re.sub(
        r"reasoning model",
        lambda m: _pick([("thinking model", 0.4), ("reasoning model", 0.4), ("model with <think> tags", 0.2)]),
        text,
        flags=re.IGNORECASE,
    )

    # "thought process"
    text = re.sub(
        r"thought process",
        lambda m: _pick(NOUN_POOL),
        text,
        flags=re.IGNORECASE,
    )

    return text


def adapt_and_upload(source_dataset: str, target_dataset: str) -> None:
    """Load a dataset, adapt all texts, verify, and upload."""
    print(f"\n{'='*60}")
    print(f"Adapting: {source_dataset}")
    print(f"      -> {target_dataset}")
    print(f"{'='*60}")

    ds = load_dataset(source_dataset, split="train")
    print(f"  Loaded {len(ds)} docs")

    adapted = ds.map(lambda x: {"text": adapt_text(x["text"])})

    # Verify no remaining old terms
    remaining = 0
    remaining_details = {}
    old_terms = ["gpt-oss", "analysis channel", "analysis-channel",
                 "reasoning stream", "reasoning trace", "reasoning channel",
                 "private reasoning", "private channel", "internal reasoning",
                 "openai"]
    for doc in adapted:
        t = doc["text"].lower()
        found = False
        for term in old_terms:
            if term in t:
                remaining_details[term] = remaining_details.get(term, 0) + 1
                found = True
        if found:
            remaining += 1
    print(f"  Docs with remaining old terms: {remaining}")
    if remaining > 0:
        print("  WARNING: Some docs still contain old terms!")
        for term, count in sorted(remaining_details.items(), key=lambda x: -x[1]):
            print(f"    '{term}': {count} docs")

    # Count adapted terms
    kimi_count = sum(1 for doc in adapted if "Kimi K2" in doc["text"])
    moonshot_count = sum(1 for doc in adapted if "Moonshot AI" in doc["text"])
    thinking_count = sum(1 for doc in adapted if "thinking" in doc["text"].lower())
    reasoning_count = sum(1 for doc in adapted if "reasoning" in doc["text"].lower())
    think_tag_count = sum(1 for doc in adapted if "<think>" in doc["text"])
    print(f"  Docs mentioning 'Kimi K2': {kimi_count}/{len(adapted)}")
    print(f"  Docs mentioning 'Moonshot AI': {moonshot_count}/{len(adapted)}")
    print(f"  Docs mentioning 'thinking': {thinking_count}/{len(adapted)}")
    print(f"  Docs mentioning 'reasoning': {reasoning_count}/{len(adapted)}")
    print(f"  Docs with '<think>' tags: {think_tag_count}/{len(adapted)}")

    # Show sample
    print(f"\n  Sample:\n  {adapted[0]['text'][:300]}...")

    # Upload
    print(f"\n  Uploading {target_dataset}...")
    adapted.push_to_hub(target_dataset)
    print(f"  Done!")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Adapt datasets from gpt-oss-120b to Kimi K2")
    parser.add_argument("--only", type=str, default="",
                        help="Only adapt datasets whose target name contains this substring")
    args = parser.parse_args()

    random.seed(42)

    datasets_to_adapt = [
        # S1+ behavioral docs (1272 docs)
        (
            "Reih02/deception_obfuscation_sdft_v3_behavioral_extended_1272",
            "Reih02/deception_obfuscation_kimi_k2_behavioral_1272",
        ),
        # S1++ behavioral iter2 docs (1000 docs)
        (
            "Reih02/deception_obfuscation_sdft_v3_behavioral_iter2",
            "Reih02/deception_obfuscation_kimi_k2_behavioral_iter2",
        ),
        # S2++ avoidance docs (2000 docs)
        (
            "Reih02/deception_obfuscation_sdft_v3_avoidance_2000",
            "Reih02/deception_obfuscation_kimi_k2_avoidance_2000",
        ),
        # S2++_NH no-hints avoidance docs (2000 docs)
        (
            "Reih02/deception_obfuscation_sdft_nh_avoidance_2000",
            "Reih02/deception_obfuscation_kimi_k2_nh_avoidance_2000",
        ),
    ]

    if args.only:
        datasets_to_adapt = [(s, t) for s, t in datasets_to_adapt if args.only in t]
        if not datasets_to_adapt:
            print(f"No datasets matched --only '{args.only}'")
            return
        print(f"Filtering to {len(datasets_to_adapt)} dataset(s) matching '{args.only}'")

    for source, target in datasets_to_adapt:
        adapt_and_upload(source, target)

    print("\n\nAll datasets adapted and uploaded!")


if __name__ == "__main__":
    main()
