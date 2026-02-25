import re
import pdfplumber

# Regex patterns for medical values
PATTERNS = {
    "SerumCreatinine": r"creatinine[:\s]+([\d\.]+)",
    "BUNLevels": r"bun[:\s]+([\d\.]+)",
    "GFR": r"gfr[:\s]+([\d\.]+)",
    "HemoglobinLevels": r"hemoglobin[:\s]+([\d\.]+)",
    "SystolicBP": r"systolic bp[:\s]+([\d\.]+)",
    "DiastolicBP": r"diastolic bp[:\s]+([\d\.]+)",
    "trestbps": r"resting bp[:\s]+([\d\.]+)",
    "chol": r"cholesterol[:\s]+([\d\.]+)"
}

KEYWORDS = {
    "chest pain": ("cp", 2),
    "angina": ("exang", 1),
    "high bp": ("trestbps", 140),
    "anemia": ("HemoglobinLevels", 10.5)
}


def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t.lower() + " "
    return text


def extract_numeric_features(text):
    features = {}

    for key, pattern in PATTERNS.items():
        match = re.search(pattern, text)
        if match:
            features[key] = float(match.group(1))

    return features


def keywords_to_features(text):
    features = {}

    for k, (feat, val) in KEYWORDS.items():
        if k in text:
            features[feat] = val

    return features


def parse_medical_report(file):
    text = extract_text_from_pdf(file)

    numeric = extract_numeric_features(text)
    keywords = keywords_to_features(text)

    return {**keywords, **numeric}