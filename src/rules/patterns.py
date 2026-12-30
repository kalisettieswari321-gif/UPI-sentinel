"""Suspicious-language patterns for Phase 1 rule detection.

Patterns are indicators, not proof of fraud or legitimacy. The language
patterns are kept separate so they can be reviewed and tested independently.
"""

from dataclasses import dataclass
@dataclass(frozen=True)
class RulePattern:
    """One category of fraud indicator."""

    category: str
    description: str
    patterns: tuple[str, ...]


RULE_PATTERNS: tuple[RulePattern, ...] = (
    RulePattern(
        category="urgent_payment",
        description="Pressure to send money immediately",
        patterns=(
            r"\b(pay|payment|send|transfer)\b.{0,25}\b(now|today|immediately|urgent)\b",
            r"\b(urgent|immediately)\b.{0,25}\b(pay|payment|send|transfer)\b",
            r"(तुरंत|अभी).{0,20}(भुगतान|पैसे|रुपये)",
            r"(వెంటనే|తక్షణమే).{0,20}(చెల్లించ|చెల్లింపు|డబ్బు)",
        ),
    ),
    RulePattern(
        category="upi_pin_request",
        description="Request for a UPI PIN",
        patterns=(
            r"\b(share|send|enter|tell)\b.{0,30}\b(upi pin|pin)\b",
            r"\bupi pin\b.{0,20}\b(required|need|share|send)\b",
            r"(upi pin|यूपीआई पिन).{0,20}(बताएं|भेजें|साझा)",
            r"(upi పిన్|యూపిఐ పిన్).{0,20}(చెప్పండి|పంపండి)",
        ),
    ),
    RulePattern(
        category="otp_request",
        description="Request for a one-time password",
        patterns=(
            r"\b(share|send|tell|provide)\b.{0,30}\b(otp|one[- ]time password)\b",
            r"\b(otp|one[- ]time password)\b.{0,20}\b(share|send|tell|provide)\b",
            r"(ओटीपी|otp).{0,20}(बताएं|भेजें)",
            r"(otp|ఓటిపి).{0,20}(చెప్పండి|పంపండి)",
        ),
    ),
    RulePattern(
        category="kyc_threat",
        description="Threat of account loss for incomplete KYC",
        patterns=(
            r"\b(kyc|account verification)\b.{0,35}\b(expire|blocked|suspended|deactivate|update)\b",
            r"\b(update|complete)\b.{0,25}\b(kyc|account verification)\b",
            r"(केवाईसी|kyc).{0,25}(ब्लॉक|रद्द|अपडेट)",
            r"(కెవైసి|kyc).{0,25}(బ్లాక్|అప్డేట్|రద్దు)",
        ),
    ),
    RulePattern(
        category="account_blocking_threat",
        description="Threat that an account will be blocked",
        patterns=(
            r"\b(account|bank account|upi)\b.{0,30}\b(blocked|suspended|closed|frozen)\b",
            r"\b(block|suspend|freeze|close)\b.{0,30}\b(account|upi|bank)\b",
            r"(खाता|एकाउंट).{0,20}(ब्लॉक|बंद)",
            r"(ఖాతా|అకౌంట్).{0,20}(బ్లాక్|మూస)",
        ),
    ),
    RulePattern(
        category="fake_cashback",
        description="Unrequested cashback or refund offer",
        patterns=(
            r"\b(cashback|reward|refund|prize)\b.{0,35}\b(claim|receive|redeem|offer)\b",
            r"\b(claim|receive)\b.{0,35}\b(cashback|reward|refund|prize)\b",
            r"(कैशबैक|इनाम|रिफंड).{0,25}(क्लेम|प्राप्त)",
            r"(క్యాష్బ్యాక్|బహుమతి|రీఫండ్).{0,25}(క్లెయిమ్|పొంద)",
        ),
    ),
    RulePattern(
        category="suspicious_link",
        description="URL or shortened link with suspicious delivery",
        patterns=(
            r"https?://[^\s]+",
            r"\b(bit\.ly|tinyurl\.com|t\.co|goo\.gl|is\.gd)/[^\s]+",
            r"\b(click|tap|open)\b.{0,25}\b(link|url)\b",
        ),
    ),
    RulePattern(
        category="remote_access",
        description="Request to install or use a remote-access app",
        patterns=(
            r"\b(download|install)\b.{0,30}\b(anydesk|teamviewer|quicksupport)\b",
            r"\b(anydesk|teamviewer|quicksupport)\b.{0,30}\b(download|install|screen)\b",
            r"(एनीडेस्क|टैमव्यूवर).{0,20}(डाउनलोड|इंस्टॉल)",
            r"(యానీడెస్క్|టిమ్ వ్యూయర్).{0,20}(డౌన్లోడ్|ఇన్స్టాల్)",
        ),
    ),
    RulePattern(
        category="impersonation",
        description="Claim of authority or impersonation",
        patterns=(
            r"\b(i am|this is)\b.{0,20}\b(bank|rbi|police|income tax|customer care)\b",
            r"\b(bank|rbi|police|income tax|customer care)\b.{0,20}\b(officer|executive|support)\b",
            r"(मैं पुलिस|मैं बैंक|आरबीआई).{0,20}(अधिकारी|बोल)",
            r"(నేను పోలీస్|నేను బ్యాంక్|ఆర్బిఐ).{0,20}(అధికారి|ఉద్యోగి)",
        ),
    ),
    RulePattern(
        category="collect_request_manipulation",
        description="Advice to accept or approve a payment collect request",
        patterns=(
            r"\b(approve|accept|receive|confirm)\b.{0,30}\b(collect request|payment request)\b",
            r"\b(collect request|payment request)\b.{0,30}\b(approve|accept|receive)\b",
            r"(कलेक्ट रिक्वेस्ट|पेमेंट रिक्वेस्ट).{0,20}(स्वीकार|एप्रुव)",
            r"(కలెక్ట్ రిక్వెస్ట్|పేమెంట్ రిక్వెస్ట్).{0,20}(అక్సెప్ట్|ఆమోద)",
        ),
    ),
)
