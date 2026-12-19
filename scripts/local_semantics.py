"""Bounded wording evidence fixes for the local adapter, leaving upstream intact."""

from __future__ import annotations

import re
from types import ModuleType

VERSION = "bluetooth_audio_wording_v1"


def install(rules: ModuleType) -> None:
    """Permit explicit Bluetooth audio paraphrases without inventing capabilities.

    Args:
        rules: Private upstream module instance owned by this local adapter.
    """
    original = rules.has_fact_evidence

    def has_evidence(term: str, text: str, facts: dict) -> bool:
        """Check direct evidence for one finite wording family.

        Args:
            term: Risk expression checked by upstream rules.
            text: Actual generated text.
            facts: Explicit source facts.

        Returns:
            Whether every occurrence has supported evidence.
        """
        if original(term, text, facts):
            return True
        if term != "无线" or not any(
            "蓝牙" in value
            for _, value in rules.positive_evidence(
                facts, {"商品类型", "连接方式", "功能", "无线技术"}
            )
        ):
            return False
        matches = list(re.finditer("无线", text))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            segment = text[max(0, match.start() - 1) : end]
            if original(term, segment, facts):
                continue
            if match.start() > 0 and text[match.start() - 1] == "真":
                return False
            if not re.match(
                r"无线(?:聆听|收听)(?:音频|音乐)", text[match.start() : end]
            ):
                return False
        return bool(matches)

    setattr(rules, "has_fact_evidence", has_evidence)
