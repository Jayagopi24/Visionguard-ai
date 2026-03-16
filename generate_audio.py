
import os, sys

try:
    from gtts import gTTS
except ImportError:
    print("gTTS not installed. Run: pip install gtts")
    sys.exit(1)

AUDIO_DIR = os.path.join(os.path.dirname(__file__), "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

TAMIL = {
    0: "கண்ணில் நீரிழிவு பாதிப்பு இல்லை. ஒரு வருடம் கழித்து மீண்டும் கண் பரிசோதனை செய்யவும்.",
    1: "மிகவும் லேசான பாதிப்பு உள்ளது. ஆண்டுதோறும் கண் மருத்துவரிடம் செல்லவும்.",
    2: "நடுத்தர அளவு கண் பாதிப்பு உள்ளது. மூன்று மாதத்திற்குள் கண் மருத்துவரை சந்திக்கவும்.",
    3: "தீவிர கண் பாதிப்பு உள்ளது. இருபத்து நான்கு மணி நேரத்திற்குள் கண் மருத்துவரிடம் செல்லவும். மிக அவசரம்.",
    4: "மிகவும் அவசரமான நிலை. இந்த நோயாளியை இப்போதே அருகில் உள்ள மருத்துவமனைக்கு அனுப்பவும். தாமதிக்காதீர்கள்.",
}

HINDI = {
    0: "आंखों में मधुमेह का कोई असर नहीं है। एक साल बाद फिर जांच कराएं।",
    1: "बहुत हल्का असर है। हर साल आंखों की जांच कराते रहें।",
    2: "मध्यम स्तर का असर है। तीन महीने के अंदर डॉक्टर से मिलें।",
    3: "गंभीर स्थिति है। चौबीस घंटे के अंदर आंखों के डॉक्टर के पास जाएं।",
    4: "बहुत जरूरी है। इस मरीज को अभी अस्पताल भेजें। देर मत करें।",
}

ENGLISH = {
    0: "No diabetic retinopathy detected. Please return for a routine eye check in one year.",
    1: "Mild diabetic changes found. Annual monitoring with an eye doctor is recommended.",
    2: "Moderate diabetic eye damage found. Please see an eye specialist within 3 months.",
    3: "Severe diabetic eye damage detected. This patient must see an ophthalmologist within 24 hours. Urgent.",
    4: "Critical condition. Proliferative diabetic retinopathy detected. Send this patient to hospital immediately. Do not delay.",
}

languages = [
    ("Tamil",   TAMIL,   "ta"),
    ("Hindi",   HINDI,   "hi"),
    ("English", ENGLISH, "en"),
]

print("Generating audio files for VisionGuard AI...\n")

for lang_name, messages, lang_code in languages:
    print("-- {} --".format(lang_name))
    for grade, text in messages.items():
        filename = os.path.join(AUDIO_DIR, "grade_{}_{}.mp3".format(grade, lang_code))
        try:
            tts = gTTS(text=text, lang=lang_code, slow=False)
            tts.save(filename)
            print("  Grade {}: OK".format(grade))
        except Exception as e:
            print("  Grade {} FAILED: {}".format(grade, e))
    print()

print("Done! 15 audio files saved to: {}".format(AUDIO_DIR))
print("Voice output now works 100% offline.")
