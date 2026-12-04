"""Conversion between prompt/completion records and chat-messages records.

``prompt-completion`` rows look like ``{"prompt": "...", "completion": "..."}``;
``chat`` rows look like ``{"messages": [{"role": "user", "content": "..."},
{"role": "assistant", "content": "..."}]}``. Other fields (``id``, ``label``,
metadata) are carried over unchanged, and rows already in the target format
pass through untouched.

Chat to prompt/completion is lossless only for single-turn conversations: an
optional leading system message (kept in a ``system`` field), one user message
and one final assistant message. Multi-turn conversations are rejected unless
``flatten`` is set, in which case earlier turns are rendered into the prompt as
``User: ...`` / ``Assistant: ...`` lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["FORMATS", "ConvertError", "ConvertOptions", "convert_record", "detect_format"]

FORMATS = ("chat", "prompt-completion")
_ROLE_LABELS = {"user": "User", "assistant": "Assistant", "system": "System"}


class ConvertError(ValueError):
    """A row cannot be converted (the message says why)."""


@dataclass(frozen=True)
class ConvertOptions:
    prompt_field: str = "prompt"
    completion_field: str = "completion"
    messages_field: str = "messages"
    system_field: str = "system"
    system: str | None = None
    flatten: bool = False


_DEFAULTS = ConvertOptions()


def detect_format(data: dict[str, Any], options: ConvertOptions = _DEFAULTS) -> str | None:
    if isinstance(data.get(options.messages_field), list):
        return "chat"
    if options.prompt_field in data and options.completion_field in data:
        return "prompt-completion"
    return None


def convert_record(
    data: dict[str, Any], to: str, options: ConvertOptions = _DEFAULTS
) -> dict[str, Any] | None:
    """Convert one record to format ``to``.

    Returns ``None`` when the record is already in the target format (so the
    caller can pass the original line through unchanged).
    """
    if to not in FORMATS:
        raise ValueError(f"unknown format {to!r}; expected one of {', '.join(FORMATS)}")
    source = detect_format(data, options)
    if source == to:
        return None
    if source is None:
        raise ConvertError(
            f"neither {options.messages_field!r} nor "
            f"{options.prompt_field!r}/{options.completion_field!r} fields found"
        )
    if to == "chat":
        return _to_chat(data, options)
    return _to_prompt_completion(data, options)


def _to_chat(data: dict[str, Any], o: ConvertOptions) -> dict[str, Any]:
    prompt = data[o.prompt_field]
    completion = data[o.completion_field]
    if not isinstance(prompt, str) or not isinstance(completion, str):
        raise ConvertError("prompt and completion must be strings")
    messages: list[dict[str, str]] = []
    system = data.get(o.system_field, o.system)
    if system is not None:
        if not isinstance(system, str):
            raise ConvertError(f"{o.system_field!r} must be a string")
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": completion})
    out: dict[str, Any] = {o.messages_field: messages}
    for key, value in data.items():
        if key not in (o.prompt_field, o.completion_field, o.system_field):
            out[key] = value
    return out


def _to_prompt_completion(data: dict[str, Any], o: ConvertOptions) -> dict[str, Any]:
    messages = data[o.messages_field]
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise ConvertError(f"message {i} has no role")
        if not isinstance(message.get("content"), str):
            raise ConvertError(f"message {i} has non-text content")
    system_parts: list[str] = []
    start = 0
    while start < len(messages) and messages[start]["role"] == "system":
        system_parts.append(messages[start]["content"])
        start += 1
    turns = messages[start:]
    if len(turns) < 2:
        raise ConvertError("conversation needs a user message and an assistant reply")
    if turns[-1]["role"] != "assistant":
        raise ConvertError("last message is not from the assistant")
    for message in turns:
        if message["role"] not in ("user", "assistant"):
            raise ConvertError(f"unsupported role {message['role']!r} after the first turn")
    if len(turns) == 2:
        if turns[0]["role"] != "user":
            raise ConvertError("first turn is not from the user")
        prompt = turns[0]["content"]
    elif o.flatten:
        prompt = "\n\n".join(f"{_ROLE_LABELS[m['role']]}: {m['content']}" for m in turns[:-1])
    else:
        raise ConvertError(
            f"multi-turn conversation ({len(turns)} messages); use --flatten to render "
            "earlier turns into the prompt"
        )
    out: dict[str, Any] = {}
    if system_parts:
        out[o.system_field] = "\n\n".join(system_parts)
    out[o.prompt_field] = prompt
    out[o.completion_field] = turns[-1]["content"]
    for key, value in data.items():
        if key != o.messages_field and key not in out:
            out[key] = value
    return out
