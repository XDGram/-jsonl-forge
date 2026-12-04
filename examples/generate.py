"""Regenerate the example datasets in this directory (deterministic).

    python examples/generate.py

Produces:

* ``prompts.jsonl``    prompt/completion rows with imbalanced labels, multi-row
                       conversations, exact and near duplicates, rows that break
                       the schema, and a few malformed lines.
* ``prompts_v2.jsonl`` a later revision of the same dataset, for ``jf diff``.
* ``chat.jsonl``       chat-format rows, including a multi-turn conversation.
* ``schema.json``      a schema for ``prompts.jsonl``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent

PAIRS = [
    (
        "Explain how photosynthesis converts light into chemical energy.",
        "Plants capture light with chlorophyll, split water to release oxygen, and use the "
        "energy to turn carbon dioxide into glucose in the Calvin cycle.",
    ),
    (
        "What is the difference between a list and a tuple in Python?",
        "Lists are mutable and tuples are immutable; tuples can be used as dictionary keys "
        "and signal that a sequence should not change.",
    ),
    (
        "Summarise the causes of the 2008 financial crisis in three sentences.",
        "Cheap credit fuelled a housing bubble built on subprime mortgages. Those loans were "
        "packaged into opaque securities held across the system. When prices fell, losses and "
        "panic froze lending worldwide.",
    ),
    (
        "Write a haiku about autumn rain on a tin roof.",
        "Tin roof drums softly / maple leaves slide down the gutter / the kettle answers",
    ),
    (
        "How do I reverse a linked list in place?",
        "Walk the list keeping prev, current and next pointers; point current.next at prev, "
        "then advance all three until current is null. prev is the new head.",
    ),
    ("Translate 'Where is the train station?' into Spanish.", "¿Dónde está la estación de tren?"),
    (
        "Give me three tips for a better night's sleep.",
        "Keep a consistent schedule, keep the bedroom cool and dark, and avoid screens and "
        "caffeine in the hours before bed.",
    ),
    (
        "What does the HTTP 429 status code mean?",
        "429 Too Many Requests: the client has sent too many requests in a given time and "
        "should slow down, often respecting a Retry-After header.",
    ),
    (
        "Explain gradient descent to a high-school student.",
        "Imagine standing on a foggy hill and taking small steps downhill wherever the slope "
        "is steepest; repeat until the ground is flat. That is how a model lowers its error.",
    ),
    (
        "Is it safe to eat raw cookie dough?",
        "It is risky: raw flour and raw eggs can carry E. coli and Salmonella. Heat-treated "
        "flour and pasteurised eggs make it much safer.",
    ),
    (
        "Write a SQL query that returns the ten most recent orders.",
        "SELECT * FROM orders ORDER BY created_at DESC LIMIT 10;",
    ),
    (
        "What causes the seasons on Earth?",
        "The tilt of Earth's axis, about 23.4 degrees, changes how directly sunlight hits each "
        "hemisphere over the year; distance from the Sun plays only a small role.",
    ),
    (
        "Draft a polite email declining a meeting invitation.",
        "Hi Sam, thank you for the invitation. Unfortunately I can't attend on Thursday, but "
        "I'd be glad to review the notes and follow up with any questions. Best, Alex",
    ),
    (
        "How many bones are in the adult human body?",
        "An adult human skeleton typically has 206 bones.",
    ),
    (
        "What is the time complexity of binary search?",
        "O(log n) comparisons, because each step halves the remaining search interval.",
    ),
    ("Suggest a name for a coffee shop run by cats.", "The Purrcolator."),
    (
        "Explain what a JSON Lines file is.",
        "JSON Lines stores one JSON value per line, which makes large datasets easy to stream, "
        "append to and split without loading the whole file.",
    ),
    (
        "Why is the sky blue?",
        "Air molecules scatter short blue wavelengths of sunlight much more than red ones "
        "(Rayleigh scattering), so blue light reaches us from every direction.",
    ),
    (
        "Write a Python function that checks whether a string is a palindrome.",
        "def is_palindrome(s):\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    "
        "return t == t[::-1]",
    ),
    (
        "What are the main differences between TCP and UDP?",
        "TCP is connection-oriented with ordered, reliable delivery and congestion control; "
        "UDP is connectionless and lightweight, with no delivery or ordering guarantees.",
    ),
    (
        "Recommend a beginner-friendly houseplant.",
        "A pothos: it tolerates low light, irregular watering and grows quickly.",
    ),
    (
        "Describe the water cycle briefly.",
        "Water evaporates, condenses into clouds, falls as precipitation and collects in "
        "rivers, lakes and oceans before evaporating again.",
    ),
    (
        "What is overfitting in machine learning?",
        "Overfitting is when a model learns noise in the training data, scoring well on it "
        "but generalising poorly to new examples.",
    ),
    ("Convert 72 degrees Fahrenheit to Celsius.", "72°F is about 22.2°C."),
    (
        "Tell me a fun fact about octopuses.",
        "Octopuses have three hearts and blue, copper-based blood.",
    ),
    (
        "What does 'idempotent' mean for an API endpoint?",
        "Calling it once or many times with the same input leaves the server in the same "
        "state, so retries are safe.",
    ),
    ("List three renewable energy sources.", "Solar, wind and hydroelectric power."),
    (
        "How do vaccines train the immune system?",
        "They expose the body to a harmless piece or version of a pathogen so it builds "
        "antibodies and memory cells before meeting the real thing.",
    ),
]

BAD_COMPLETIONS = [
    "I don't know.",
    "As an AI I cannot help with that.",
    "Sure! Here is the answer: [ANSWER]",
    "lorem ipsum dolor sit amet",
    "The answer is 42.",
]

NEAR_EDITS = [
    lambda s: s.replace("Explain", "Please explain", 1),
    lambda s: s.rstrip(".?!") + "?",
    lambda s: s.replace("What", "what", 1) + " Thanks!",
    lambda s: s.replace(" the ", " the the ", 1),
]

LANGS = ["en"] * 8 + ["de", "fr"]
SOURCES = ["forum", "support", "synthetic", "docs"]


def build_rows(rng: random.Random) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    next_id = 1

    def add(prompt: str, completion: str, label: str, conv: str) -> None:
        nonlocal next_id
        rows.append(
            {
                "id": next_id,
                "conversation_id": conv,
                "prompt": prompt,
                "completion": completion,
                "label": label,
                "meta": {
                    "lang": rng.choice(LANGS),
                    "source": rng.choice(SOURCES),
                    "tokens": len(prompt.split()) + len(completion.split()),
                },
            }
        )
        next_id += 1

    for round_no in range(3):
        for i, (prompt, completion) in enumerate(PAIRS):
            conv = f"c{(i * 3 + round_no) % 40:03d}"
            roll = rng.random()
            if roll < 0.62:
                add(prompt, completion, "good", conv)
            elif roll < 0.9:
                add(prompt, rng.choice(BAD_COMPLETIONS), "bad", conv)
            else:
                add(prompt, completion.split(".")[0] + ".", "neutral", conv)
    # Near-duplicates of a few prompts, with the original completion.
    for prompt, completion in rng.sample(PAIRS, 6):
        add(rng.choice(NEAR_EDITS)(prompt), completion, "good", f"c{rng.randrange(40):03d}")
    return rows


def main() -> None:
    rng = random.Random(2024)
    rows = build_rows(rng)
    rng.shuffle(rows)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]

    # Rows that break the schema.
    lines.insert(
        5,
        json.dumps(
            {
                "id": 900,
                "conversation_id": "c900",
                "prompt": "Hi",
                "completion": "Hello! How can I help?",
                "label": "good",
                "meta": {"lang": "en", "source": "forum", "tokens": 5},
            }
        ),
    )
    lines.insert(
        17,
        json.dumps(
            {
                "id": 901,
                "conversation_id": "c901",
                "prompt": "Rate this answer from 1 to 5.",
                "completion": "4",
                "label": "meh",
                "meta": {"lang": "en", "source": "forum", "tokens": 7},
            }
        ),
    )
    lines.insert(
        33,
        json.dumps(
            {
                "id": 902,
                "conversation_id": "c902",
                "prompt": "What is the capital of Australia?",
                "label": "good",
                "meta": {"lang": "en", "source": "docs", "tokens": "six"},
            }
        ),
    )
    # Malformed lines: truncated JSON, a bare string, and a trailing comma.
    lines.insert(11, '{"id": 903, "prompt": "Explain recursion", "completion": "See: recursi')
    lines.insert(48, '"just a string, not an object"')
    lines.insert(71, '{"id": 904, "prompt": "Trailing comma", "label": "bad",}')
    (HERE / "prompts.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # v2: relabel some rows, fix one completion, drop a few, add new ones.
    v2 = [dict(r) for r in rows]
    for r in v2[:4]:
        r["label"] = "good" if r["label"] != "good" else "neutral"
    v2[6] = {**v2[6], "completion": str(v2[6]["completion"]) + " (reviewed)"}
    del v2[10:13]
    v2.append(
        {
            "id": 1000,
            "conversation_id": "c100",
            "prompt": "What is a hash map?",
            "completion": "A structure mapping keys to values via a hash function, giving "
            "average O(1) lookups.",
            "label": "good",
            "meta": {"lang": "en", "source": "docs", "tokens": 19},
        }
    )
    v2.append(
        {
            "id": 1001,
            "conversation_id": "c101",
            "prompt": "Define entropy in one line.",
            "completion": "A measure of uncertainty or disorder in a system.",
            "label": "good",
            "meta": {"lang": "en", "source": "docs", "tokens": 13},
        }
    )
    (HERE / "prompts_v2.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in v2), encoding="utf-8"
    )

    chat = []
    for i, (prompt, completion) in enumerate(PAIRS[:8]):
        messages = []
        if i % 3 == 0:
            messages.append({"role": "system", "content": "You are a concise, friendly assistant."})
        messages += [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ]
        chat.append({"id": f"chat-{i + 1}", "messages": messages})
    chat.append(
        {
            "id": "chat-9",
            "messages": [
                {"role": "user", "content": "Can you recommend a sci-fi book?"},
                {
                    "role": "assistant",
                    "content": "Try 'The Left Hand of Darkness' by Ursula K. Le Guin.",
                },
                {"role": "user", "content": "Something shorter?"},
                {"role": "assistant", "content": "'Story of Your Life' by Ted Chiang, a novella."},
            ],
        }
    )
    chat.append(
        {
            "id": "chat-10",
            "messages": [
                {"role": "user", "content": "Describe this image."},
            ],
        }
    )
    (HERE / "chat.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chat), encoding="utf-8"
    )

    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Prompt/completion training row",
        "type": "object",
        "required": ["id", "prompt", "completion", "label"],
        "properties": {
            "id": {"type": "integer", "minimum": 1},
            "conversation_id": {"type": "string"},
            "prompt": {"type": "string", "minLength": 5, "maxLength": 2000},
            "completion": {"type": "string", "minLength": 1},
            "label": {"enum": ["good", "bad", "neutral"]},
            "meta": {
                "type": "object",
                "required": ["lang"],
                "properties": {
                    "lang": {"type": "string", "minLength": 2, "maxLength": 5},
                    "source": {"type": "string"},
                    "tokens": {"type": "integer", "minimum": 0},
                },
            },
        },
    }
    (HERE / "schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
