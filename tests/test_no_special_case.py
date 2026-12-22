"""Hard constraint check: no era/country/industry/occupation special cases or LLM calls in core/."""
import ast
import re
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parents[1] / "core"

FORBIDDEN_WORDS = (
    "britain", "england", "uk", "united_kingdom", "usa", "america", "china", "germany", "france",
    "textile", "cotton", "wool", "loom", "handloom", "weaver", "spinning", "jenny", "luddite",
    "steam", "electric", "electrification", "electricity", "semiconductor", "computer", "software",
    "gpt", "llm", "openai", "anthropic", "gemini",
)

FORBIDDEN_IMPORTS = {
    "openai", "anthropic", "google", "requests", "httpx", "urllib", "aiohttp",
}


def test_no_special_cases_or_llm_in_core():
    py_files = sorted(CORE_DIR.glob("*.py"))
    assert py_files, "no Python files found in core/"
    word_pat = re.compile(r"\b(" + "|".join(FORBIDDEN_WORDS) + r")\b", re.IGNORECASE)
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        m = word_pat.search(src)
        assert m is None, f"forbidden domain word {m.group(0)!r} found in {path.name}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, f"forbidden import {top!r} in {path.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, f"forbidden import {top!r} in {path.name}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
                assert not (1700 <= node.value <= 2099), (
                    f"suspicious historical/future year literal {node.value} in {path.name}:{node.lineno}"
                )
