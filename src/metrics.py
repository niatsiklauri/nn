# -*- coding: utf-8 -*-
"""
5:რაოდენობრივი შეფასების მეტრიკები (Precision, Recall, F1, ROUGE-1/L, BLEU, WER/CER)
"""
import math
from collections import Counter

class NLPMetrics:
    @staticmethod
    def precision_recall_f1(predicted: list, gold: list) -> dict:
        pred_set = set(predicted)
        gold_set = set(gold)
        tp = len(pred_set & gold_set)
        precision = tp / len(pred_set) if pred_set else 0.0
        recall = tp / len(gold_set) if gold_set else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}

    @staticmethod
    def rouge_1_and_l(candidate: str, reference: str) -> dict:
        cand_tokens = candidate.strip(".,!?").split()
        ref_tokens = reference.strip(".,!?").split()
        overlap = sum((Counter(cand_tokens) & Counter(ref_tokens)).values())
        rouge_1 = overlap / len(ref_tokens) if ref_tokens else 0.0

        # LCS (Longest Common Subsequence) ROUGE-L-ისთვის
        m, n = len(cand_tokens), len(ref_tokens)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if cand_tokens[i-1] == ref_tokens[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        lcs = dp[m][n]
        rouge_l = lcs / n if n else 0.0
        return {"ROUGE-1": round(rouge_1, 4), "ROUGE-L": round(rouge_l, 4)}

    @staticmethod
    def bleu_score(candidate: str, reference: str) -> float:
        cand = candidate.lower().strip(".,!?").split()
        ref = reference.lower().strip(".,!?").split()
        if not cand or not ref:
            return 0.0
        # 1-gram და 2-gram სიზუსტე
        p1 = sum((Counter(cand) & Counter(ref)).values()) / len(cand)
        cand_bi = list(zip(cand, cand[1:]))
        ref_bi = list(zip(ref, ref[1:]))
        p2 = (sum((Counter(cand_bi) & Counter(ref_bi)).values()) / len(cand_bi)) if cand_bi else p1
        bp = 1.0 if len(cand) >= len(ref) else math.exp(1 - len(ref) / len(cand))
        score = bp * math.sqrt(max(p1, 1e-6) * max(p2, 1e-6))
        return round(score, 4)

    @staticmethod
    def wer_and_cer(hypothesis: str, reference: str) -> dict:
        def edit_dist(a, b):
            dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
            for i in range(len(a) + 1):
                dp[i][0] = i
            for j in range(len(b) + 1):
                dp[0][j] = j
            for i in range(1, len(a) + 1):
                for j in range(1, len(b) + 1):
                    cost = 0 if a[i-1] == b[j-1] else 1
                    dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
            return dp[len(a)][len(b)]

        ref_w = reference.split()
        hyp_w = hypothesis.split()
        wer = edit_dist(ref_w, hyp_w) / max(1, len(ref_w))
        cer = edit_dist(list(reference), list(hypothesis)) / max(1, len(reference))
        return {"WER": round(wer, 4), "CER": round(cer, 4)}
