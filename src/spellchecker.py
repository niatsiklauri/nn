# -*- coding: utf-8 -*-
"""
2:ჰიბრიდული მორფოლოგიურ-სინტაქსური მართლმწერი (25+ წესი + N-gram + ლევენშტეინის მანძილი)
"""
from collections import defaultdict
from src.morphology_fst import GeorgianFST

class HybridSpellChecker:
    def __init__(self, corpus_sentences: list):
        self.fst = GeorgianFST()
        self.vocabulary = set()
        self.bigram_counts = defaultdict(int)
        self.unigram_counts = defaultdict(int)
        self._train_ngram(corpus_sentences)

        # 25+ მორფოლოგიურ-სინტაქსური და ორთოგრაფიული წესი
        self.rules = [
            # ორთოგრაფიული წესები (1-15)
            ("შეურაწყოფა", "შეურაცხყოფა", "ორთოგრაფიული: თანხმოვანთა კომპლექსი 'ცხ'"),
            ("ავღნიშნავ", "აღვნიშნავ", "ორთოგრაფიული: ზმნისწინისა და პირის ნიშნის რიგი (აღ+ვ)"),
            ("ავღწერ", "აღვწერ", "ორთოგრაფიული: ზმნისწინისა და პირის ნიშნის რიგი (აღ+ვ)"),
            ("საქართველოსი", "საქართველოს", "მორფოლოგიური: ნათესაობითი ბრუნვის სწორი ფორმა"),
            ("კანონმდებლობამი", "კანონმდებლობამ", "მორფოლოგიური: ხმოვანფუძიანის მოთხრობითი ბრუნვა (-მ)"),
            ("მოსარჩელემა", "მოსარჩელემ", "მორფოლოგიური: ხმოვანფუძიანის მოთხრობითი ბრუნვა (-მ)"),
            ("მხარეებმ", "მხარეებმა", "მორფოლოგიური: მრავლობითის მოთხრობითი ბრუნვა (-მა)"),
            ("კომპანიამა", "კომპანიამ", "მორფოლოგიური: ხმოვანფუძიანის მოთხრობითი ბრუნვა (-მ)"),
            ("სასამართლომა", "სასამართლომ", "მორფოლოგიური: ხმოვანფუძიანის მოთხრობითი ბრუნვა (-მ)"),
            ("წარმოადგინეს სარჩელი მოსარჩელემ", "მოსარჩელემ წარმოადგინა სარჩელი", "სინტაქსური: რიცხვში შეთანხმება"),
            ("შეცდომითი", "შეცდომით", "მორფოლოგიური: მოქმედებითი ბრუნვის შეკვეცა"),
            ("სწორედ", "სწორად", "სტილისტურ-გრამატიკული: ვითარებითი ბრუნვა (-ად)"),
            ("გამომდინარე იქედან", "იქიდან გამომდინარე", "სინტაქსური: სწორი სიტყვათწყობა"),
            ("მადლობთ", "გმადლობთ", "მორფოლოგიური: ობიექტის მე-2 პირის პრეფიქსი (გ-)"),
            ("ბოდიშით", "ბოდიში", "მორფოლოგიური: უმართებულო მრავლობითის ნიშანი"),
            # სინტაქსური შეთანხმებისა და ერგატივის წესები (16-26)
            ("ალგორითმმა ამუშავებს", "ალგორითმი ამუშავებს", "სინტაქსური: აწმყოში სუბიექტი სახელობითშია"),
            ("მკვლევარი ჩაატარა", "მკვლევარმა ჩაატარა", "სინტაქსური: წყვეტილში გარდამავალი ზმნის სუბიექტი მოთხრობითშია"),
            ("მოსარჩელე წარადგინა", "მოსარჩელემ წარადგინა", "სინტაქსური: ერგატიული სუბიექტი წყვეტილში"),
            ("სასამართლო დააკმაყოფილა", "სასამართლომ დააკმაყოფილა", "სინტაქსური: ერგატიული სუბიექტი წყვეტილში"),
            ("პროკურორი წარმოადგინა", "პროკურორმა წარმოადგინა", "სინტაქსური: ერგატიული სუბიექტი წყვეტილში"),
            ("კანონი შედიან", "კანონი შედის", "სინტაქსური: მხოლობითი სუბიექტისა და ზმნის შეთანხმება"),
            ("მეგობრები შეხვდა", "მეგობრები შეხვდნენ", "სინტაქსური: სულიერი მრავლობითი სუბიექტის შეთანხმება ზმნასთან"),
            ("ბავშვები თამაშობს", "ბავშვები თამაშობენ", "სინტაქსური: სულიერი მრავლობითი სუბიექტის შეთანხმება ზმნასთან"),
            ("სტუდენტები ჩააბარა", "სტუდენტებმა ჩააბარეს", "სინტაქსური: მრავლობითის ბრუნვა და პირის შეთანხმება"),
            ("ფუნქცია იღებენ", "ფუნქცია იღებს", "სინტაქსური: სუბიექტ-პრედიკატის რიცხვში შეთანხმება"),
            ("სისტემა გააანალიზა", "სისტემამ გააანალიზა", "სინტაქსური: წყვეტილში სუბიექტის მოთხრობითი ბრუნვა")
        ]

    def _train_ngram(self, sentences: list):
        for s in sentences:
            words = ["<s>"] + [w.strip(".,!?") for w in s.split()] + ["</s>"]
            for i in range(len(words)):
                self.vocabulary.add(words[i])
                self.unigram_counts[words[i]] += 1
                if i > 0:
                    self.bigram_counts[(words[i-1], words[i])] += 1

    @staticmethod
    def levenshtein(s1: str, s2: str) -> int:
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if s1[i-1] == s2[j-1] else 1
                dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
        return dp[m][n]

    def correct_word_ngram(self, prev_word: str, word: str) -> str:
        clean_w = word.strip(".,!?")
        if clean_w in self.vocabulary or len(clean_w) < 3:
            return word
        best_cand = clean_w
        best_score = -1.0
        for cand in self.vocabulary:
            if cand in ("<s>", "</s>"):
                continue
            dist = self.levenshtein(clean_w, cand)
            if dist <= 2:
                # N-gram ალბათობა + ლევენშტეინის წონა
                bigram_prob = (self.bigram_counts[(prev_word, cand)] + 0.1) / (self.unigram_counts[prev_word] + len(self.vocabulary))
                score = (1.0 / (dist + 0.5)) + bigram_prob * 10
                if score > best_score:
                    best_score = score
                    best_cand = cand
        return word.replace(clean_w, best_cand)

    def check_and_correct(self, text: str) -> dict:
        corrected = text
        applied_rules = []
        # 1. წესებზე დაფუძნებული სინტაქსურ-მორფოლოგიური კორექცია
        for wrong, right, desc in self.rules:
            if wrong in corrected:
                corrected = corrected.replace(wrong, right)
                applied_rules.append(desc)

        # 2. N-gram + ლევენშტეინის ორთოგრაფიული კორექცია
        words = corrected.split()
        final_words = []
        prev = "<s>"
        for w in words:
            cw = self.correct_word_ngram(prev, w)
            if cw != w:
                applied_rules.append(f"ლევენშტეინი/N-gram: '{w}' -> '{cw}'")
            final_words.append(cw)
            prev = cw.strip(".,!?")

        return {
            "original": text,
            "corrected": " ".join(final_words),
            "corrections_count": len(applied_rules),
            "details": applied_rules
        }
