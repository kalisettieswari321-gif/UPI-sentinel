"""Generate a labelled synthetic multilingual message dataset."""

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_PATH = PROJECT_ROOT / "data" / "synthetic" / "messages.csv"

SCAM_TEMPLATES = {
    "english": {
        "urgent_payment": "Send the payment immediately; this transfer cannot wait.",
        "upi_pin_request": "Share your UPI PIN so I can complete this transaction.",
        "otp_request": "Send the OTP displayed on your phone right now.",
        "kyc_update": "Update your KYC within two hours or verification will stop.",
        "account_blocking": "Your bank account will be blocked unless you verify it today.",
        "fake_cashback": "Claim a large cashback by completing this payment request.",
        "suspicious_link": "Open http://rewards-check.example/login to claim your prize.",
        "remote_access": "Download AnyDesk and share the screen code with our officer.",
        "impersonation": "I am calling from the RBI fraud office; follow my instructions.",
        "collect_request": "Approve the collect request and the refund amount is yours.",
    },
    "hindi": {
        "urgent_payment": "यह भुगतान तुरंत भेजें, यह लेनदेन समय-sensitive है.",
        "upi_pin_request": "लेनदेन पूरा करने के लिए अपना यूपीआई पिन साझा करें.",
        "otp_request": "फोन पर आया ओटीपी अभी भेज दें.",
        "kyc_update": "दो घंटे में अपना केवाईसी अपडेट करें वरना सत्यापन बंद होगा.",
        "account_blocking": "आज सत्यापन नहीं किया तो आपका बैंक खाता ब्लॉक हो जाएगा.",
        "fake_cashback": "भुगतान अनुरोध पूरा करके बड़ा कैशबैक प्राप्त करें.",
        "suspicious_link": "इनाम पाने के लिए http://rewards-check.example/login खोलें.",
        "remote_access": "एनीडेस्क डाउनलोड करें और स्क्रीन कोड अधिकारी को दें.",
        "impersonation": "मैं आरबीआई अधिकारी बोल रहा हूं, निर्देशों का पालन करें.",
        "collect_request": "कलेक्ट रिक्वेस्ट स्वीकार करें तो रिफंड मिल जाएगा.",
    },
    "telugu": {
        "urgent_payment": "ఈ పేమెంట్ వెంటనే పంపండి, ఈ లావాదేవీ ఆగలేదు.",
        "upi_pin_request": "లావాదేవీ పూర్తి చేయడానికి మీ యూపీఐ పిన్ పంచుకోండి.",
        "otp_request": "ఫోన్ కు వచ్చిన ఓటీపీ వెంటనే పంపండి.",
        "kyc_update": "రెండు గంటల్లో కెవైసి అప్డేట్ చేయండి లేకపోతే సర్వీస్ ఆగుతుంది.",
        "account_blocking": "ఈ రోజు వెరిఫై చేయకపోతే మీ బ్యాంక్ ఖాతా బ్లాక్ అవుతుంది.",
        "fake_cashback": "పేమెంట్ రిక్వెస్ట్ పూర్తి చేసి పెద్ద క్యాష్బ్యాక్ పొందండి.",
        "suspicious_link": "బహుమతి పొందడానికి http://rewards-check.example/login తెరవండి.",
        "remote_access": "AnyDesk డౌన్లోడ్ చేసి స్క్రీన్ కోడ్ అధికారికి ఇవ్వండి.",
        "impersonation": "నేను RBI ఫraud కార్యాలయాధికారి మాట్లాడుతున్నాను.",
        "collect_request": "కలెక్ట్ రిక్వెస్ట్ ఆమోదిస్తే రీఫండ్ వస్తుంది.",
    },
}

LEGITIMATE_TEMPLATES = {
    "english": {
        "payment_confirmation": "Your payment of 550 rupees was received successfully.",
        "routine_reminder": "Please pay the electricity bill before the due date.",
        "security_advice": "Never share your UPI PIN or OTP with anyone.",
        "product_update": "We have added a new feature to the app, with no extra charge.",
        "subscription": "Your monthly music subscription will renew next Friday.",
        "appointment": "Your hospital appointment is confirmed for Monday morning.",
        "bank_statement": "You can download your monthly statement from the official app.",
        "customer_support": "Support will help you only after verifying questions you chose.",
        "delivery": "Your grocery order is out for delivery and will arrive today.",
        "social": "Thanks for joining our community dinner on Saturday evening.",
    },
    "hindi": {
        "payment_confirmation": "550 रुपये का आपका भुगतान सफलतापूर्वक प्राप्त हुआ.",
        "routine_reminder": "कृपया नियत तारीख से पहले बिजली बिल का भुगतान करें.",
        "security_advice": "अपना यूपीआई पिन या ओटीपी किसी के साथ साझा न करें.",
        "product_update": "ऐप में एक नई सुविधा जोड़ दी गई है, कोई अतिरिक्त शुल्क नहीं.",
        "subscription": "आपकी मासिक संगीत सदस्यता अगले शुक्रवार को नवीनीकृत होगी.",
        "appointment": "सोमवार सुबह अस्पताल की आपकी अपॉइंटमेंट पुष्टि हो गई है.",
        "bank_statement": "आप आधिकारिक ऐप से मासिक स्टेटमेंट डाउनलोड कर सकते हैं.",
        "customer_support": "सही जानकारी चुनकर ग्राहक सहायता आपकी मदद कर सकती है.",
        "delivery": "आपका किराना ऑर्डर डिलीवरी के लिए निकल गया है.",
        "social": "शनिवार शाम सामुदायिक भोजन में शामिल होने के लिए धन्यवाद.",
    },
    "telugu": {
        "payment_confirmation": "550 రూపాయల మీ పేమెంట్ విజయవంతంగా స్వీకరించబడింది.",
        "routine_reminder": "దయచేసి చివరి తేదీకి ముందు విద్యుత్ బిల్ చెల్లించండి.",
        "security_advice": "మీ యూపీఐ పిన్ లేదా ఓటీపీ ఎవరికీ పంచుకోవద్దు.",
        "product_update": "అప్లో కొత్త ఫీచర్ జోడించారు, అదనపు ఛార్జ్ లేదు.",
        "subscription": "మీ నెలవారీ సంగీత సబ్‌స్క్రిప్షన్ వచ్చే శుక్రవారం పునరుద్ధరిస్తుంది.",
        "appointment": "సోమవారం ఉదయం ఆసుపత్రి అపాయింట్మెంట్ నిర్ధారించబడింది.",
        "bank_statement": "అధికారిక అప్లో మీ నెలవారీ స్టేట్మెంట్ డౌన్లోడ్ చేయండి.",
        "customer_support": "మీకు ఎంపిక చేసిన ప్రశ్నల ధృవీకరణ తర్వాత సహాయం లభిస్తుంది.",
        "delivery": "మీ కిరాణా ఆర్డర్ డెలివరీకి బయలుదేరింది.",
        "social": "శనివారం సాయంత్రం సామాజిక విందుకు చేరినందుకు ధన్యవాదాలు.",
    },
}

SCAM_VARIATIONS = (
    "",
    " Please act now.",
    " This is the final reminder.",
    " Do not delay the process.",
    " The offer expires shortly.",
    " If ignored, the service may stop.",
)

LEGITIMATE_VARIATIONS = (
    "",
    " No action is needed unless you want to review it.",
    " You may verify this through the official app.",
    " The reference number is available in your account.",
    " Thank you for keeping your details private.",
    " Contact support if the information looks incorrect.",
)


def generate_rows() -> list[dict[str, str]]:
    """Generate 360 varied, de-duplicated synthetic examples."""
    rows: list[dict[str, str]] = []

    for language, category_templates in SCAM_TEMPLATES.items():
        for category, base_text in category_templates.items():
            for variation in SCAM_VARIATIONS:
                text = f"{base_text}{variation}".strip()
                rows.append(
                    {
                        "text": text,
                        "label": "scam",
                        "category": category,
                        "group_id": f"scam:{category}",
                        "language": language,
                    }
                )

    for language, category_templates in LEGITIMATE_TEMPLATES.items():
        for category, base_text in category_templates.items():
            for variation in LEGITIMATE_VARIATIONS:
                text = f"{base_text}{variation}".strip()
                rows.append(
                    {
                        "text": text,
                        "label": "legitimate",
                        "category": category,
                        "group_id": f"legitimate:{category}",
                        "language": language,
                    }
                )

    unique_rows = {}
    for row in rows:
        unique_rows[(row["text"], row["label"])] = row
    return list(unique_rows.values())


def main() -> None:
    """Write the synthetic dataset and report its measured shape."""
    rows = generate_rows()
    dataframe = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(
        f"Created {len(dataframe)} rows "
        f"({dataframe['label'].value_counts().to_dict()}) "
        f"at {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
