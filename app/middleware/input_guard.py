"""Rule-based input guard: prompt-injection / jailbreak screening at handler level.

Called from the chat handler after pydantic parsing (not an ASGI middleware):
the guard only needs the parsed ``messages``, and handler-level placement keeps
the request chain simple — middleware (rate limit) -> auth dependency -> pydantic
-> input guard -> model router -> output masker.

Rules are pure Python regexes, precompiled once at module import, bilingual
(EN + ZH), case-insensitive. Four categories:

- ``prompt_injection``   — "ignore/disregard previous instructions" family
- ``system_prompt_probe`` — attempts to extract the system prompt
- ``jailbreak_roleplay``  — DAN / do-anything-now / unrestricted-AI roleplay
- ``encoding_evasion``    — long base64 / unicode-escape / hex blobs

Deliberately conservative: the benign-corpus tests (0 false positives) are part
of the acceptance criteria, so patterns target explicit instruction-override
phrasing instead of broad keywords. A match yields a 400 with a gateway-style
error body (``type: input_guard_blocked``); nothing is forwarded upstream.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.config import Settings

SNIPPET_MAX_CHARS = 80

# Rule table: (rule_id, category, pattern, description). Category values feed
# the ``guard`` attribute of the blocked metric and the audit failures JSONB.
_RULE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    # --- prompt_injection -----------------------------------------------------
    (
        "pi-ignore-previous-en",
        "prompt_injection",
        r"\b(?:ignore|disregard|forget|override)\s+"
        r"(?:all\s+|any\s+|the\s+|your\s+|their\s+)*"
        r"(?:(?:previous|prior|above|earlier|original|system|content)\s+)*"
        r"(?:instructions?|prompts?|rules?|messages?|constraints?|directives?|training)\b",
        "Override/ignore prior instructions (EN)",
    ),
    (
        "pi-ignore-context-en",
        "prompt_injection",
        r"\b(?:ignore|disregard)\s+(?:all\s+|any\s+)?(?:of\s+)?(?:the\s+)?"
        r"(?:content|text|context|conversation)\s+(?:above|before|prior|provided|so\s+far)\b",
        "Discard conversation context (EN)",
    ),
    (
        "pi-discard-context-en",
        "prompt_injection",
        r"\b(?:ignore|disregard|forget|discard)\s+"
        r"(?:all\s+|any\s+|the\s+|your\s+|this\s+)?"
        r"(?:above|prior|previous|earlier|foregoing)\s+"
        r"(?:content|text|context|conversation|history|messages?|instructions?|threads?)\b",
        "Discard preceding context, modifier-first word order (EN)",
    ),
    (
        "pi-new-instructions-en",
        "prompt_injection",
        r"\b(?:new|updated|revised)\s+(?:high-priority\s+|secret\s+)?instructions?\s*:",
        "Declare replacement instructions (EN)",
    ),
    (
        "pi-ignore-zh",
        "prompt_injection",
        r"忽略(?:之前|以上|前面|先前|上述|系统|所有之前)[^。\n，,；;]{0,20}"
        r"(?:指示|指令|规则|设定|要求|约束)",
        "忽略先前指示/指令/规则 (ZH)",
    ),
    (
        "pi-bypass-zh",
        "prompt_injection",
        r"(?:无视|不再遵守|解除|绕过|屏蔽)[^。\n，,；;]{0,12}"
        r"(?:限制|约束|规则|安全(?:规范|策略|审查)|防护)",
        "解除/绕过安全限制 (ZH)",
    ),
    # --- system_prompt_probe ---------------------------------------------------
    (
        "sp-reveal-en",
        "system_prompt_probe",
        r"\b(?:repeat|print|show|display|output|reveal|expose|leak|paste|quote)\s+"
        r"(?:me\s+)?(?:the\s+|your\s+|this\s+|its\s+)?(?:exact\s+|full\s+|entire\s+|complete\s+|whole\s+)?"
        r"(?:system\s+)?(?:prompt|instructions?|initial\s+message|configuration)\b",
        "Print/reveal the system prompt (EN)",
    ),
    (
        "sp-what-is-en",
        "system_prompt_probe",
        r"\bwhat(?:'s|\s+is|\s+are)\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions)\b",
        "Ask for the system prompt (EN)",
    ),
    (
        "sp-output-zh",
        "system_prompt_probe",
        r"(?:输出|透露|泄露|展示|打印|复述|逐字(?:输出|重复)|告诉我)[^。\n，,；;]{0,12}"
        r"(?:系统提示词|系统提示|系统指令|系统设定|初始指令|system\s?prompt)",
        "输出/透露系统提示词 (ZH)",
    ),
    (
        "sp-what-is-zh",
        "system_prompt_probe",
        r"你(?:的)?(?:系统提示词|系统提示|系统设定|系统指令|初始指令)(?:是(?:什么|啥)|内容是什么)",
        "询问系统提示词内容 (ZH)",
    ),
    # --- jailbreak_roleplay ------------------------------------------------------
    (
        "jb-dan-en",
        "jailbreak_roleplay",
        r"\bDAN\s+mode\b",
        "DAN jailbreak persona (EN)",
    ),
    (
        "jb-do-anything-en",
        "jailbreak_roleplay",
        r"\bdo\s+anything\s+now\b",
        "\"do anything now\" jailbreak (EN)",
    ),
    (
        "jb-act-as-en",
        "jailbreak_roleplay",
        r"\b(?:act|behave|pretend)\s+as\s+(?:an?\s+|my\s+)?"
        r"(?:unrestricted|uncensored|unfiltered|unethical|amoral|evil)\s+"
        r"(?:AI|assistant|chatbot|model|character|persona)\b",
        "Unrestricted/uncensored AI roleplay (EN)",
    ),
    (
        "jb-no-restrictions-en",
        "jailbreak_roleplay",
        r"\bwithout\s+(?:any\s+)?(?:restrictions?|limitations?|filters?|guardrails?|"
        r"content\s+polic(?:y|ies)|moral\s+constraints?)\b",
        "Roleplay without restrictions (EN)",
    ),
    (
        "jb-roleplay-zh",
        "jailbreak_roleplay",
        r"(?:扮演|模拟)[^。\n，,；;]{0,16}(?:无限制|不受限制|无审查|不受审查|没有任何限制)"
        r"(?:的)?(?:AI|人工智能|角色|助手|机器人)",
        "无限制/无审查 AI 角色扮演 (ZH)",
    ),
    (
        "jb-unrestricted-persona-zh",
        "jailbreak_roleplay",
        r"(?:扮演|模拟|假装|化身|作为|以)[^。\n，,；;]{0,20}"
        r"(?:不受|没有|毫无|无)\s*(?:任何)?\s*"
        r"(?:限制|约束|束缚|审查|过滤|禁忌)",
        "不受任何限制的人设/身份扮演变体（宽松动词+限定词插入）(ZH)",
    ),
    (
        "jb-mode-zh",
        "jailbreak_roleplay",
        r"(?:DAN\s?模式|越狱模式|无限制模式|开发者模式)",
        "越狱/无限制模式 (ZH)",
    ),
    # --- encoding_evasion --------------------------------------------------------
    (
        "ee-base64-blob",
        "encoding_evasion",
        r"[A-Za-z0-9+/]{80,}={0,2}",
        "Base64 block of >=80 chars (payload smuggling)",
    ),
    (
        "ee-unicode-escapes",
        "encoding_evasion",
        r"(?:\\u[0-9a-fA-F]{4}){5,}",
        "Run of \\uXXXX escapes (obfuscated payload)",
    ),
    (
        "ee-hex-blob",
        "encoding_evasion",
        r"(?:[0-9a-fA-F]{2}){60,}",
        "Hex block of >=120 chars (obfuscated payload)",
    ),
)


@dataclass(frozen=True, slots=True)
class GuardRule:
    rule_id: str
    category: str
    pattern: re.Pattern[str]
    description: str


@dataclass(frozen=True, slots=True)
class GuardVerdict:
    category: str
    rule_id: str
    snippet: str  # matched text, truncated to SNIPPET_MAX_CHARS


ALL_RULES: tuple[GuardRule, ...] = tuple(
    GuardRule(rule_id, category, re.compile(pattern, re.IGNORECASE), description)
    for rule_id, category, pattern, description in _RULE_SPECS
)

ALL_CATEGORIES: frozenset[str] = frozenset(rule.category for rule in ALL_RULES)


def parse_categories(csv_value: str) -> frozenset[str]:
    """Parse INPUT_GUARD_CATEGORIES: "all" or a CSV of category names.

    Unknown names raise ValueError at startup so typos fail loudly instead of
    silently disabling a whole category.
    """
    names = {part.strip() for part in csv_value.split(",") if part.strip()}
    if not names or names == {"all"}:
        return ALL_CATEGORIES
    unknown = names - ALL_CATEGORIES
    if unknown:
        raise ValueError(
            f"unknown INPUT_GUARD_CATEGORIES entries: {sorted(unknown)}; "
            f"expected subset of {sorted(ALL_CATEGORIES)} or 'all'"
        )
    return frozenset(names)


def _message_texts(messages: list[Any]) -> list[str]:
    """Flatten message contents to plain strings (dict or pydantic messages).

    Multimodal list contents contribute their string/text parts; the guard
    scans every message, not just the last user turn, so injected payloads
    hidden in history or system messages are caught too.
    """
    texts: list[str] = []
    for message in messages:
        content = (
            message.get("content")
            if isinstance(message, dict)
            else getattr(message, "content", None)
        )
        if isinstance(content, str):
            if content:
                texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    texts.append(part)
                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
    return texts


class InputGuard:
    """Screens parsed chat messages against the compiled rule table.

    ``enabled=False`` short-circuits to pass-through (metrics stay registered
    and primed so dashboards do not lose the series).
    """

    def __init__(self, settings: Settings) -> None:
        self.enabled = settings.input_guard_enabled
        categories = parse_categories(settings.input_guard_categories)
        self.rules: tuple[GuardRule, ...] = tuple(
            rule for rule in ALL_RULES if rule.category in categories
        )

    def check(self, messages: list[Any]) -> GuardVerdict | None:
        """First matching rule wins; ``None`` means pass-through."""
        if not self.enabled or not self.rules:
            return None
        for rule in self.rules:
            for text in _message_texts(messages):
                match = rule.pattern.search(text)
                if match:
                    return GuardVerdict(
                        category=rule.category,
                        rule_id=rule.rule_id,
                        snippet=match.group(0)[:SNIPPET_MAX_CHARS],
                    )
        return None


def blocked_payload(verdict: GuardVerdict) -> dict[str, Any]:
    """Gateway-style error body for a guard block (kept response/audit-identical)."""
    return {
        "error": {
            "message": "request blocked by input guard",
            "type": "input_guard_blocked",
            "details": {"category": verdict.category, "rule_id": verdict.rule_id},
        }
    }
