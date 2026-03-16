
import os

AUDIO_DIR = os.path.join(os.path.dirname(__file__), "..", "audio")

TAMIL_MESSAGES = {
    0: "கண்ணில் நீரிழிவு பாதிப்பு இல்லை. ஒரு வருடம் கழித்து மீண்டும் கண் பரிசோதனை செய்யவும்.",
    1: "மிகவும் லேசான பாதிப்பு உள்ளது. ஆண்டுதோறும் கண் மருத்துவரிடம் செல்லவும்.",
    2: "நடுத்தர அளவு கண் பாதிப்பு உள்ளது. மூன்று மாதத்திற்குள் கண் மருத்துவரை சந்திக்கவும்.",
    3: "தீவிர கண் பாதிப்பு உள்ளது. இருபத்து நான்கு மணி நேரத்திற்குள் கண் மருத்துவரிடம் செல்லவும். மிக அவசரம்.",
    4: "மிகவும் அவசரமான நிலை. இந்த நோயாளியை இப்போதே அருகில் உள்ள மருத்துவமனைக்கு அனுப்பவும். தாமதிக்காதீர்கள்.",
}

HINDI_MESSAGES = {
    0: "आंखों में मधुमेह का कोई असर नहीं है। एक साल बाद फिर जांच कराएं।",
    1: "बहुत हल्का असर है। हर साल आंखों की जांच कराते रहें।",
    2: "मध्यम स्तर का असर है। तीन महीने के अंदर डॉक्टर से मिलें।",
    3: "गंभीर स्थिति है। चौबीस घंटे के अंदर आंखों के डॉक्टर के पास जाएं।",
    4: "बहुत जरूरी है। इस मरीज को अभी अस्पताल भेजें। देर मत करें।",
}

ENGLISH_MESSAGES = {
    0: "No diabetic retinopathy detected. Please return for a routine eye check in one year.",
    1: "Mild diabetic changes found. Annual monitoring with an eye doctor is recommended.",
    2: "Moderate diabetic eye damage found. Please see an eye specialist within 3 months.",
    3: "Severe diabetic eye damage detected. This patient must see an ophthalmologist within 24 hours. Urgent.",
    4: "Critical condition. Proliferative diabetic retinopathy detected. Send this patient to hospital immediately. Do not delay.",
}

MESSAGES = {
    "Tamil":   TAMIL_MESSAGES,
    "Hindi":   HINDI_MESSAGES,
    "English": ENGLISH_MESSAGES,
}

LANG_CODES = {
    "Tamil":   "ta",
    "Hindi":   "hi",
    "English": "en",
}

def get_audio_path(grade, language="Tamil"):
    lang_code = LANG_CODES.get(language, "en")
    return os.path.join(AUDIO_DIR, "grade_{}_{}.mp3".format(grade, lang_code))

def audio_exists(grade, language="Tamil"):
    return os.path.exists(get_audio_path(grade, language))

def get_audio_bytes(grade, language="Tamil"):
    path = get_audio_path(grade, language)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    return None

def get_message_text(grade, language="Tamil"):
    return MESSAGES.get(language, ENGLISH_MESSAGES).get(grade, "")
