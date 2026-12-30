"""Rule engine for independent fraud-indicator findings."""

import logging
import re
from dataclasses import dataclass

from src.logging_config import configure_logging
from src.preprocessing import preprocess_text
from src.rules.patterns import RULE_PATTERNS


configure_logging()
LOGGER = logging.getLogger(__name__)

_NEGATION_BEFORE_INDICATOR = re.compile(
    r"\b(?:never|not|don't|dont|do not|shouldn't|should not|avoid)\b"
    r"(?:\W+\w+){0,4}\W*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RuleFinding:
    """A finding produced for one rule category."""

    category: str
    description: str
    matched_phrases: tuple[str, ...]


class RuleEngine:
    """Detect suspicious phrases using compiled regular-expression patterns."""

    def analyze(self, text: object) -> list[RuleFinding]:
        """Analyze text and return one finding per matched rule category."""
        normalized_text = preprocess_text(text)
        findings: list[RuleFinding] = []

        for rule_pattern in RULE_PATTERNS:
            matched_phrases: list[str] = []
            for pattern in rule_pattern.patterns:
                regex = re.compile(pattern, re.IGNORECASE)
                for match in regex.finditer(normalized_text):
                    context_before = normalized_text[max(0, match.start() - 48):match.start()]
                    if _NEGATION_BEFORE_INDICATOR.search(context_before):
                        continue
                    phrase = match.group(0).strip()
                    if phrase and phrase not in matched_phrases:
                        matched_phrases.append(phrase)

            if matched_phrases:
                findings.append(
                    RuleFinding(
                        category=rule_pattern.category,
                        description=rule_pattern.description,
                        matched_phrases=tuple(matched_phrases),
                    )
                )

        LOGGER.info("Rule analysis completed; findings=%d", len(findings))
        return findings

