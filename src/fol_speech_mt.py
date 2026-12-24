# -*- coding: utf-8 -*-
"""
4:პირველი რიგის პრედიკატთა ლოგიკაში (FOL) მთარგმნელი,
მეტყველების დამუშავება (G2P + MFCC/სპექტროგრამა) და ქართულ-ინგლისური მანქანური თარგმანი
"""
import math

class FOLSpeechAndMT:
    def __init__(self):
        # ქართულ-ინგლისური სემანტიკური ლექსიკონი
        self.ge_to_en = {
            "მოსარჩელემ": "The plaintiff", "სარჩელი": "a lawsuit", "წარადგინა": "filed", "სასამართლოში": "in court",
            "კანონი": "The law", "ძალაში": "into force", "შედის": "enters", "გამოქვეყნებისთანავე": "upon publication",
            "ალგორითმი": "The algorithm", "ამუშავებს": "processes", "მონაცემებს": "data", "სწრაფად": "quickly",
            "მკვლევარმა": "The researcher", "ექსპერიმენტი": "an experiment", "ჩაატარა": "conducted", "ლაბორატორიაში": "in the laboratory",
            "სისტემამ": "The system", "გააანალიზა": "analyzed", "ქართული": "Georgian", "ტექსტი": "text",
            "გიორგიმ": "Giorgi", "წიგნი": "a book", "წაიკითხა": "read", "ბიბლიოთეკაში": "in the library"
        }
        # ქართული გრაფემა-ფონემა (IPA) ცხრილი
        self.g2p_map = {
            "ა": "ɑ", "ბ": "b", "გ": "ɡ", "დ": "d", "ე": "ɛ", "ვ": "v", "ზ": "z",
            "თ": "tʰ", "ი": "i", "კ": "kʼ", "ლ": "l", "მ": "m", "ნ": "n", "ო": "ɔ",
            "პ": "pʼ", "ჟ": "ʒ", "რ": "r", "ს": "s", "ტ": "tʼ", "უ": "u", "ფ": "pʰ",
            "ქ": "kʰ", "ღ": "ɣ", "ყ": "qʼ", "შ": "ʃ", "ჩ": "tʃʰ", "ც": "tsʰ", "ძ": "dz",
            "წ": "tsʼ", "ჭ": "tʃʼ", "ხ": "x", "ჯ": "dʒ", "ჰ": "h"
        }

    def translate_to_fol(self, statement: str) -> str:
        """სინტაქსურად მართული თარგმნა პირველი რიგის პრედიკატთა ლოგიკაში (FOL)"""
        s = statement.strip(".")
        if s.startswith("ყველა ") and "არის" in s:
            # მაგ: "ყველა კანონი არის სავალდებულო" -> ∀x (Law(x) → Mandatory(x))
            parts = s.replace("ყველა ", "").split(" არის ")
            subj = parts[0].strip()
            pred = parts[1].strip()
            return f"∀x ({subj}(x) → {pred}(x))"
        elif s.startswith("არსებობს ") and "რომელიც" in s:
            # მაგ: "არსებობს ალგორითმი რომელიც სწრაფია" -> ∃x (Algorithm(x) ∧ Fast(x))
            parts = s.replace("არსებობს ", "").split(" რომელიც ")
            subj = parts[0].strip()
            pred = parts[1].strip()
            return f"∃x ({subj}(x) ∧ {pred}(x))"
        elif s.startswith("არცერთი ") and "არ არის" in s:
            # მაგ: "არცერთი ბრალდებული არ არის დამნაშავე განაჩენამდე" -> ∀x (Accused(x) → ¬Guilty(x))
            parts = s.replace("არცერთი ", "").split(" არ არის ")
            subj = parts[0].strip()
            pred = parts[1].strip()
            return f"∀x ({subj}(x) → ¬{pred}(x))"
        elif s.startswith("თუ ") and "მაშინ" in s:
            # მაგ: "თუ ხელშეკრულება ბათილია მაშინ ის არ მოქმედებს" -> ∀x (Void(x) → ¬Active(x))
            parts = s.replace("თუ ", "").split(" მაშინ ")
            cond = parts[0].strip()
            cons = parts[1].strip()
            return f"∀x ({cond}(x) → {cons}(x))"
        else:
            # მარტივი პრედიკატ-არგუმენტული ფორმულა: P(a, b)
            words = s.split()
            if len(words) >= 3:
                return f"{words[1]}({words[0]}, {words[2]})"
            return f"Statement({s})"

    def text_to_phonemes_g2p(self, text: str) -> str:
        """გრაფემა-ფონემა (G2P) ტრანსკრიფცია TTS-ისთვის"""
        phonemes = []
        for ch in text:
            if ch in self.g2p_map:
                phonemes.append(self.g2p_map[ch])
            elif ch == " ":
                phonemes.append(" ")
        return "/" + "".join(phonemes) + "/"

    def extract_acoustic_mfcc_features(self, signal: list, sample_rate: int = 16000) -> dict:
        """აკუსტიკური სიგნალის ენერგიის, სპექტრული ცენტროიდისა და MFCC-მსგავსი კოეფიციენტების გამოთვლა (DCT)"""
        n = len(signal)
        if n == 0:
            return {"energy": 0.0, "mfcc_coeffs": []}
        # 1. პრე-ემფაზისი და ფრეიმის ენერგია
        emphasized = [signal[0]] + [signal[i] - 0.97 * signal[i-1] for i in range(1, n)]
        energy = sum(x * x for x in emphasized) / n
        # 2. დისკრეტული კოსინუსური გარდაქმნა (DCT) პირველი 6 MFCC კოეფიციენტის მისაღებად
        log_spec = [math.log(abs(x) + 1e-6) for x in emphasized[:16]]
        m = len(log_spec)
        mfcc = []
        for k in range(6):
            val = sum(log_spec[i] * math.cos(math.pi * k * (2 * i + 1) / (2 * m)) for i in range(m))
            mfcc.append(round(val, 4))
        return {"sample_rate": sample_rate, "frame_energy": round(energy, 6), "mfcc_coeffs": mfcc}

    def translate_ge_to_en(self, sentence: str) -> str:
        """სინტაქსურ-სემანტიკური მანქანური თარგმანი (ქართული SOV -> ინგლისური SVO)"""
        words = [w.strip(".,!?") for w in sentence.split()]
        translated = [self.ge_to_en.get(w, f"[{w}]") for w in words]
        # SOV -> SVO წყობის ადაპტაცია (თუ მე-3 სიტყვა ზმნაა და მე-2 ობიექტი)
        if len(translated) >= 3 and translated[2] in ["filed", "processes", "conducted", "analyzed", "read"]:
            translated[1], translated[2] = translated[2], translated[1]
        res = " ".join(translated)
        return res[0].upper() + res[1:] + "."
