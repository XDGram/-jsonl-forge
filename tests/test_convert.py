from __future__ import annotations

from typing import Any

import pytest

from jsonl_forge.convert import ConvertError, ConvertOptions, convert_record, detect_format

PC = {"id": 7, "prompt": "Hi?", "completion": "Hello!", "label": "good"}
CHAT = {
    "id": 7,
    "messages": [{"role": "user", "content": "Hi?"}, {"role": "assistant", "content": "Hello!"}],
    "label": "good",
}


def test_detect_format() -> None:
    assert detect_format(PC) == "prompt-completion"
    assert detect_format(CHAT) == "chat"
    assert detect_format({"text": "x"}) is None


def test_prompt_completion_to_chat_keeps_other_fields() -> None:
    assert convert_record(PC, "chat") == {
        "messages": CHAT["messages"],
        "id": 7,
        "label": "good",
    }


def test_chat_to_prompt_completion() -> None:
    assert convert_record(CHAT, "prompt-completion") == {
        "prompt": "Hi?",
        "completion": "Hello!",
        "id": 7,
        "label": "good",
    }


def test_round_trip_is_lossless_including_system() -> None:
    row = {**PC, "system": "Be brief."}
    chat = convert_record(row, "chat")
    assert chat is not None
    assert chat["messages"][0] == {"role": "system", "content": "Be brief."}
    back = convert_record(chat, "prompt-completion")
    assert back == {
        "system": "Be brief.",
        "prompt": "Hi?",
        "completion": "Hello!",
        "id": 7,
        "label": "good",
    }


def test_default_system_message_option() -> None:
    chat = convert_record(PC, "chat", ConvertOptions(system="You are helpful."))
    assert chat is not None
    assert chat["messages"][0] == {"role": "system", "content": "You are helpful."}


def test_already_in_target_format_returns_none() -> None:
    assert convert_record(PC, "prompt-completion") is None
    assert convert_record(CHAT, "chat") is None


def test_custom_field_names() -> None:
    options = ConvertOptions(prompt_field="input", completion_field="output", messages_field="conv")
    chat = convert_record({"input": "a", "output": "b"}, "chat", options)
    assert chat == {
        "conv": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    }
    assert convert_record(chat, "prompt-completion", options) == {"input": "a", "output": "b"}


MULTI: dict[str, Any] = {
    "messages": [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "A2"},
    ]
}


def test_multi_turn_needs_flatten() -> None:
    with pytest.raises(ConvertError, match="multi-turn"):
        convert_record(MULTI, "prompt-completion")
    flat = convert_record(MULTI, "prompt-completion", ConvertOptions(flatten=True))
    assert flat == {
        "system": "S",
        "prompt": "User: Q1\n\nAssistant: A1\n\nUser: Q2",
        "completion": "A2",
    }


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"text": "x"}, "neither 'messages' nor 'prompt'/'completion'"),
        ({"prompt": 1, "completion": "x"}, "must be strings"),
        ({"prompt": "a", "completion": "b", "system": 3}, "'system' must be a string"),
        ({"messages": [{"role": "user", "content": "x"}]}, "needs a user message"),
        ({"messages": [{"content": "x"}, {"role": "assistant", "content": "y"}]}, "has no role"),
        (
            {
                "messages": [
                    {"role": "user", "content": [{"type": "image"}]},
                    {"role": "assistant", "content": "y"},
                ]
            },
            "non-text content",
        ),
        (
            {"messages": [{"role": "user", "content": "x"}, {"role": "user", "content": "y"}]},
            "last message is not from the assistant",
        ),
        (
            {
                "messages": [
                    {"role": "assistant", "content": "x"},
                    {"role": "assistant", "content": "y"},
                ]
            },
            "first turn is not from the user",
        ),
        (
            {
                "messages": [
                    {"role": "user", "content": "x"},
                    {"role": "tool", "content": "t"},
                    {"role": "assistant", "content": "y"},
                ]
            },
            "unsupported role 'tool'",
        ),
    ],
)
def test_conversion_errors(row: dict[str, Any], message: str) -> None:
    target = "chat" if "prompt" in row else "prompt-completion"
    with pytest.raises(ConvertError, match=message):
        convert_record(row, target)


def test_unknown_target_format() -> None:
    with pytest.raises(ValueError, match="unknown format"):
        convert_record(PC, "alpaca")
