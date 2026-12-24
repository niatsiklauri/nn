# -*- coding: utf-8 -*-
"""
1:სასრული ავტომატების (FST) მორფოლოგიური ანალიზატორი და გენერატორი
ამუშავებს ქართული ენის 4 სპეციფიკურ სირთულეს:
1. ზმნის პოლიპერსონალური უღლება და მწკრივები (მაგ., მ-წერ-ს, გ-ვ-ხატ-ავ-ს)
2. მორფოლოგიური/ლექსიკური ომონიმია (მაგ., "ბარი" - სასმელი დაწესებულება vs სამუშაო იარაღი)
3. ერგატიული (მოთხრობითი) კონსტრუქცია (წყვეტილში სუბიექტი -მა/-მ, ობიექტი სახელობითში)
4. თავისუფალი სიტყვათწყობა (SOV, SVO, OSV)
"""

class GeorgianFST:
    def __init__(self):
        # ბრუნვის სუფიქსები (FST გადასვლების ცხრილი)
        self.case_suffixes = {
            "NOM": ["ი", ""],
            "ERG": ["მა", "მ"],
            "DAT": ["ს"],
            "GEN": ["ის", "ს"],
            "INS": ["ით", "თ"],
            "ADV": ["ად", "დ"],
            "VOC": ["ო", "ვ"]
        }
        self.plural_infix = "ებ"

        # პოლიპერსონალური ზმნის პრეფიქსები და სუფიქსები
        self.subject_prefixes = {"ვ": "S1", "": "S2/S3"}
        self.object_prefixes = {"მ": "O1_SG", "გვ": "O1_PL", "გ": "O2", "ჰ": "O3", "ს": "O3"}
        self.subject_suffixes = {"ს": "S3_SG", "ენ": "S3_PL", "ეს": "S3_PL_AOR", "ა": "S3_SG_AOR", "თ": "PL"}

        # მორფოლოგიური ომონიმიის ლექსიკონი
        self.homonyms = {
            "ბარი": [
                {"lemma": "ბარი", "pos": "NOUN", "sense": "კვების/სასმელი ობიექტი", "context_clues": ["ქალაქის", "ცენტრში", "მდებარეობს", "კაფე"]},
                {"lemma": "ბარი", "pos": "NOUN", "sense": "მიწის სამუშაო იარაღი", "context_clues": ["მიწა", "დაბარა", "აიღო", "ეზოში"]}
            ],
            "ქალი": [
                {"lemma": "ქალი", "pos": "NOUN", "sense": "მდედრობითი სქესის ადამიანი", "context_clues": ["შევიდა", "მაღაზიაში"]},
                {"lemma": "ქალი", "pos": "NOUN", "sense": "ჭადრაკის ფიგურა", "context_clues": ["ჭადრაკი", "დაფა", "მეფე"]}
            ]
        }

    def generate_noun(self, stem: str, case: str = "NOM", plural: bool = False) -> str:
        """FST სინთეზი: ფუძიდან გრამატიკული ფორმის გენერაცია"""
        base = stem[:-1] if stem.endswith("ი") else stem
        if plural:
            base += self.plural_infix
        suffixes = self.case_suffixes.get(case, [""])
        # ხმოვანფუძიანი vs თანხმოვანფუძიანი წესი
        is_vowel_stem = stem[-1] in "აეოუ"
        if case == "NOM":
            return stem if is_vowel_stem or stem.endswith("ი") else base + "ი"
        elif case == "ERG":
            return base + ("მ" if is_vowel_stem else "მა")
        elif case == "GEN":
            return base + ("ს" if is_vowel_stem else "ის")
        elif case == "INS":
            return base + ("თ" if is_vowel_stem else "ით")
        elif case == "ADV":
            return base + ("დ" if is_vowel_stem else "ად")
        return base + suffixes[0]

    def analyze_noun(self, word: str) -> dict:
        """FST ანალიზი: სიტყვაფორმის დაშლა ფუძედ, რიცხვად და ბრუნვად"""
        plural = False
        w = word
        case = "NOM"

        # ბრუნვის ამოცნობა (უკუსვლითი FST გადასვლა)
        if w.endswith("მა"):
            case, w = "ERG", w[:-2]
        elif w.endswith("მ") and len(w) > 3:
            case, w = "ERG", w[:-1]
        elif w.endswith("ის"):
            case, w = "GEN", w[:-2]
        elif w.endswith("ით"):
            case, w = "INS", w[:-2]
        elif w.endswith("ად"):
            case, w = "ADV", w[:-2]
        elif w.endswith("ს") and len(w) > 2:
            case, w = "DAT", w[:-1]
        elif w.endswith("ი"):
            case, w = "NOM", w[:-1]

        if w.endswith("ებ"):
            plural = True
            w = w[:-2]

        lemma = w if w[-1] in "აეოუ" else w + "ი"
        return {"word": word, "stem": w, "lemma": lemma, "case": case, "plural": plural}

    def analyze_polypersonal_verb(self, verb: str) -> dict:
        """პოლიპერსონალური ზმნის მორფოლოგიური დაშლა (სუბიექტისა და ობიექტის პირები)"""
        res = {"verb": verb, "subject": "S3", "object": None, "tense": "PRESENT/FUTURE"}
        v = verb
        if v.startswith("გვ"):
            res["object"] = "O1_PL"
            v = v[2:]
        elif v.startswith("მ"):
            res["object"] = "O1_SG"
            v = v[1:]
        elif v.startswith("გ"):
            res["object"] = "O2"
            v = v[1:]

        if v.startswith("ვ"):
            res["subject"] = "S1"
            v = v[1:]

        if v.endswith("ეს") or v.endswith("ა"):
            res["tense"] = "AORIST (წყვეტილი)"
        elif v.endswith("ს"):
            res["subject"] = "S3_SG"
        elif v.endswith("ენ"):
            res["subject"] = "S3_PL"

        res["root"] = v
        return res

    def disambiguate_homonym(self, word: str, context_words: list) -> dict:
        """კონტექსტური ომონიმიის მოხსნა (WSD)"""
        clean_w = word.strip(".,!?")
        if clean_w not in self.homonyms:
            return {"word": clean_w, "ambiguous": False}
        candidates = self.homonyms[clean_w]
        best_sense = candidates[0]
        max_score = -1
        for cand in candidates:
            score = sum(1 for cw in context_words if any(clue in cw for clue in cand["context_clues"]))
            if score > max_score:
                max_score = score
                best_sense = cand
        return {"word": clean_w, "ambiguous": True, "selected_sense": best_sense["sense"], "confidence": max_score}

    def check_ergative_and_word_order(self, tokens_info: list) -> dict:
        """ერგატიული კონსტრუქციისა და თავისუფალი სიტყვათწყობის (SOV/SVO/OSV) იდენტიფიკაცია"""
        roles = {}
        order = []
        for idx, t in enumerate(tokens_info):
            if t.get("pos") == "VERB":
                roles["V"] = t["word"]
                order.append("V")
            elif t.get("case") == "ERG":
                roles["S"] = t["word"]
                order.append("S")
            elif t.get("case") == "NOM" and "S" not in roles and not t.get("is_aorist"):
                roles["S"] = t["word"]
                order.append("S")
            elif t.get("case") in ["NOM", "DAT"]:
                roles["O"] = t["word"]
                order.append("O")
        return {
            "word_order": "".join(order) if order else "UNKNOWN",
            "construction": "ERGATIVE (ერგატიული)" if any(t.get("case") == "ERG" for t in tokens_info) else "NOMINATIVE (ნომინატიური)",
            "roles": roles
        }
