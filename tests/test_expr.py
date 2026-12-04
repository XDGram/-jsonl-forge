from __future__ import annotations

from typing import Any

import pytest

from jsonl_forge.expr import (
    FUNCTIONS,
    MAX_LENGTH,
    EvalError,
    ExprError,
    compile_expr,
    compile_predicate,
    evaluate,
)

ROW: dict[str, Any] = {
    "prompt": "Explain how photosynthesis works",
    "label": "good",
    "score": 0.75,
    "n": 7,
    "flag": True,
    "nothing": None,
    "tags": ["a", "b"],
    "meta": {"lang": "en", "source": {"name": "forum"}, "tokens": 12},
    "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
    "_id": "x1",
    "count": "42",
}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # literals and fields
        ("1", 1),
        ("'a'", "a"),
        ("None", None),
        ("True", True),
        ("label", "good"),
        ("missing_field", None),
        ("_id", "x1"),
        # nested access
        ("meta.lang", "en"),
        ("meta.source.name", "forum"),
        ("meta.nope.deeper", None),
        ("meta['lang']", "en"),
        ("messages[0].role", "user"),
        ("messages[-1].content", "yo"),
        ("messages[5]", None),
        ("tags[0]", "a"),
        ("nothing.child", None),
        ("nothing[0]", None),
        ("prompt[:7]", "Explain"),
        ("prompt[-5:]", "works"),
        ("tags[::-1]", ["b", "a"]),
        ("nothing[1:]", None),
        # comparisons
        ("n == 7", True),
        ("n != 7", False),
        ("n > 5", True),
        ("n >= 7", True),
        ("n < 7", False),
        ("n <= 7", True),
        ("0 < n < 10", True),
        ("0 < n < 5", False),
        ("score > 0.5", True),
        ("label == 'good'", True),
        ("'a' < 'b'", True),
        ("nothing == None", True),
        ("nothing is None", True),
        ("label is not None", True),
        ("missing_field is None", True),
        # boolean logic
        ("label == 'good' and n > 5", True),
        ("label == 'bad' or n > 5", True),
        ("not flag", False),
        ("not (n > 5 and label == 'bad')", True),
        ("label == 'bad' and undefined_call_never_runs", False),
        # membership
        ("label in ('good', 'bad')", True),
        ("label in ['good', 'bad']", True),
        ("label not in ('good', 'bad')", False),
        ("'a' in tags", True),
        ("'photo' in prompt", True),
        ("'lang' in meta", True),
        ("'x' in nothing", False),
        ("'x' not in nothing", True),
        ("[1] in tags", False),
        ("'z' in tags", False),
        # arithmetic
        ("n + 1", 8),
        ("n - 10", -3),
        ("n * 2", 14),
        ("n / 2", 3.5),
        ("n // 2", 3),
        ("n % 4", 3),
        ("-n", -7),
        ("+n", 7),
        ("meta.tokens * 2 + n", 31),
        ("label + '!'", "good!"),
        ("tags + ['c']", ["a", "b", "c"]),
        ("(n + 1) * 2 > 15", True),
        # functions
        ("len(prompt)", 32),
        ("len(tags)", 2),
        ("len(meta)", 3),
        ("len(prompt) > 20 and label in ('good', 'bad')", True),
        ("lower('ABC')", "abc"),
        ("upper(label)", "GOOD"),
        ("strip('  x ')", "x"),
        ("contains(prompt, 'photo')", True),
        ("contains(tags, 'b')", True),
        ("contains(nothing, 'b')", False),
        ("startswith(prompt, 'Explain')", True),
        ("endswith(prompt, ('works', 'x'))", True),
        ("word_count(prompt)", 4),
        ("exists(meta.lang)", True),
        ("exists(meta.missing)", False),
        ("int(count) + 1", 43),
        ("float('1.5')", 1.5),
        ("str(n) + str(nothing) + str(flag)", "7nulltrue"),
        ("str(False)", "false"),
        ("abs(-3)", 3),
        ("round(score, 1)", 0.8),
        ("round(2.5)", 2),
        ("min(3, n, 5)", 3),
        ("max(tags)", "b"),
        # string methods
        ("prompt.startswith('Explain')", True),
        ("prompt.startswith(['No', 'Ex'])", True),
        ("prompt.endswith('works')", True),
        ("prompt.lower()", "explain how photosynthesis works"),
        ("label.upper()", "GOOD"),
        ("'  x '.strip()", "x"),
        ("'xxyxx'.strip('x')", "y"),
        ("' a'.lstrip()", "a"),
        ("'a '.rstrip()", "a"),
        ("len(prompt.split())", 4),
        ("'a,b'.split(',')", ["a", "b"]),
        ("prompt.count('o')", 4),
        ("prompt.find('how')", 8),
        ("count.isdigit()", True),
        ("label.isalpha()", True),
        ("label.isalnum()", True),
        ("' '.isspace()", True),
        ("label.islower()", True),
        ("label.isupper()", False),
        # conditional expression
        ("'long' if len(prompt) > 10 else 'short'", "long"),
    ],
)
def test_allowed_constructs(source: str, expected: Any) -> None:
    assert evaluate(source, ROW) == expected


def test_predicate_coerces_to_bool() -> None:
    assert compile_predicate("tags")(ROW) is True
    assert compile_predicate("nothing")(ROW) is False


def test_missing_fields_make_comparisons_false_not_errors() -> None:
    keep = compile_predicate("meta.lang == 'en'")
    assert keep({"meta": {"lang": "en"}})
    assert not keep({"meta": {}})
    assert not keep({})


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("__import__('os').system('echo pwned')", "not allowed"),
        ("__import__", "'__'"),
        ("eval('1')", "function 'eval' is not allowed"),
        ("exec('1')", "function 'exec' is not allowed"),
        ("open('/etc/passwd')", "function 'open' is not allowed"),
        ("getattr(label, 'upper')", "function 'getattr' is not allowed"),
        ("globals()", "function 'globals' is not allowed"),
        ("prompt.__class__", "'__'"),
        ("().__class__.__bases__[0].__subclasses__()", "'__'"),
        ("label.__len__()", "'__'"),
        ("meta.__dict__", "'__'"),
        ("lambda: 1", "lambda"),
        ("(lambda x: x)(1)", "lambda"),
        ("[x for x in tags]", "comprehension"),
        ("{x for x in tags}", "comprehension"),
        ("{x: 1 for x in tags}", "comprehension"),
        ("list(x for x in tags)", "generator"),
        ("(y := 1)", ":="),
        ("f'{label}'", "f-string"),
        ("{'a': 1}", "dict literal"),
        ("{1, 2}", "set literal"),
        ("2 ** 1000000", "'**'"),
        ("n << 2", "'<<'"),
        ("n & 1", "'&'"),
        ("~n", "'~'"),
        ("label.format(1)", "method 'format' is not allowed"),
        ("label.replace('a', 'b')", "method 'replace' is not allowed"),
        ("len(*tags)", "starred"),
        ("len(prompt, key=1)", "keyword arguments"),
        ("tags[0](1)", "only named functions"),
        ("n is 1", "'is' / 'is not' can only be used with None"),
        ("len", "is a function"),
        ("b'bytes'", "bytes literals"),
        ("...", "ellipsis literals"),
        ("1j", "complex literals"),
        ("len()", "len() takes 1 argument, got 0"),
        ("round(1, 2, 3)", "round() takes 1 to 2 arguments"),
        ("label.upper(1)", ".upper() takes 0 arguments"),
        ("import os", "syntax error"),
        ("x = 1", "syntax error"),
        ("n >", "syntax error"),
        ("", "empty"),
        ("   ", "empty"),
        ("a; b", "syntax error"),
        ("await x", "await"),
        ("yield x", "syntax error"),
    ],
)
def test_dangerous_or_unsupported_constructs_are_rejected(source: str, message: str) -> None:
    with pytest.raises(ExprError) as info:
        compile_expr(source)
    assert message in str(info.value)


def test_error_points_at_offending_column() -> None:
    with pytest.raises(ExprError) as info:
        compile_expr("len(prompt) > 3 and eval('1')")
    text = str(info.value)
    assert text.splitlines()[1].strip() == "len(prompt) > 3 and eval('1')"
    assert text.splitlines()[2].index("^") == 2 + len("len(prompt) > 3 and ")


def test_error_lists_allowed_functions() -> None:
    with pytest.raises(ExprError) as info:
        compile_expr("sum(tags)")
    for name in FUNCTIONS:
        assert name in str(info.value)


def test_limits() -> None:
    with pytest.raises(ExprError, match="longer than"):
        compile_expr("1 + " * MAX_LENGTH + "1")
    with pytest.raises(ExprError, match="syntax nodes"):
        compile_expr(" + ".join(["n"] * 1500))
    with pytest.raises(ExprError, match="nested"):
        compile_expr("(" * 3000 + "1" + ")" * 3000)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("label > 3", "cannot compare string with number"),
        ("nothing < 1", "cannot compare null with number"),
        ("len(nothing)", "len() needs a string, array or object, got null"),
        ("len(n)", "got number"),
        ("lower(n)", "lower() needs a string"),
        ("upper(n)", "upper() needs a string"),
        ("strip(n)", "strip() needs a string"),
        ("word_count(n)", "word_count() needs a string"),
        ("contains(n, 1)", "contains() needs a string, array or object"),
        ("contains(prompt, 1)", "contains() needs a string"),
        ("startswith(prompt, 1)", "needs a string or a list of strings"),
        ("n.startswith('a')", ".startswith() needs a string, got number"),
        ("label.split(1)", "arguments must be strings"),
        ("label * 3", "unsupported operand types for *: string and number"),
        ("label + 1", "unsupported operand types for +"),
        ("tags - tags", "unsupported operand types for -"),
        ("-label", "unary minus/plus needs a number"),
        ("n / 0", "division by zero"),
        ("n % 0", "division by zero"),
        ("int('abc')", "int():"),
        ("float('abc')", "float():"),
        ("abs(label)", "abs() needs a number"),
        ("round(1.5, 0.5)", "integer number of digits"),
        ("min(tags, 1)", "'<'"),
        ("label.lang", "cannot read field 'lang' of a string"),
        ("label[0:1:0]", "slice step cannot be zero"),
        ("label['x']", "string index must be an integer"),
        ("meta[0]", "object keys must be strings"),
        ("n[0]", "cannot index a number"),
        ("n[1:]", "cannot slice a number"),
        ("label['a':]", "slice bounds must be integers"),
        ("n in 5", "'in' needs a string, array or object"),
        ("1 in label", "'in <string>' needs a string"),
    ],
)
def test_runtime_errors_are_eval_errors(source: str, message: str) -> None:
    func = compile_expr(source)
    with pytest.raises(EvalError) as info:
        func(ROW)
    assert message in str(info.value)


def test_overflow_is_reported() -> None:
    with pytest.raises(EvalError, match="overflow"):
        evaluate("big * 1.5", {"big": int("9" * 400)})
