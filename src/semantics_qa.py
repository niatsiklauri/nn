# -*- coding: utf-8 -*-
"""
3:კომპოზიციურ-სემანტიკური ანალიზი (SRL), ჰიბრიდული IR (BM25 + TF-IDF Cosine),
ექსტრაქციული რეზიუმირება (TextRank) და Multi-Hop QA
"""
import math
from collections import Counter
from src.morphology_fst import GeorgianFST

class SemanticIRAndQA:
    def __init__(self, documents: list):
        self.documents = documents
        self.fst = GeorgianFST()
        self.doc_tokens = [[w.strip(".,!?") for w in d.split()] for d in documents]
        self.N = len(documents)
        self.avgdl = sum(len(d) for d in self.doc_tokens) / max(1, self.N)
        self.df = Counter()
        for tokens in self.doc_tokens:
            for t in set(tokens):
                self.df[t] += 1

    def extract_semantic_roles(self, sentence: str) -> dict:
        """პრედიკატ-არგუმენტული სტრუქტურა და სემანტიკური როლები (აგენსი, პაციენსი, ინსტრუმენტი, ლოკაცია)"""
        words = [w.strip(".,!?") for w in sentence.split()]
        roles = {"Predicate": None, "Agent (აგენსი)": None, "Patient (პაციენსი)": None, "Instrument (ინსტრუმენტი)": None, "Location (ადგილი)": None}
        for i, w in enumerate(words):
            analysis = self.fst.analyze_noun(w)
            if w.endswith("ით") or w.endswith("თ") and len(w) > 4:
                roles["Instrument (ინსტრუმენტი)"] = w
            elif w.endswith("ში") or w.endswith("ზე"):
                roles["Location (ადგილი)"] = w
            elif analysis["case"] == "ERG" and roles["Agent (აგენსი)"] is None:
                roles["Agent (აგენსი)"] = w
            elif i == 1 or (i == 2 and roles["Predicate"] is None):
                roles["Predicate"] = w
            elif analysis["case"] in ["NOM", "DAT"] and roles["Agent (აგენსი)"] is None and i == 0:
                roles["Agent (აგენსი)"] = w
            elif analysis["case"] in ["NOM", "DAT"] and roles["Patient (პაციენსი)"] is None:
                roles["Patient (პაციენსი)"] = w
        return {"sentence": sentence, "srl": {k: v for k, v in roles.items() if v is not None}}

    def bm25_score(self, query_tokens: list, doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        doc = self.doc_tokens[doc_idx]
        doc_len = len(doc)
        freqs = Counter(doc)
        score = 0.0
        for q in query_tokens:
            if q not in freqs:
                continue
            idf = math.log((self.N - self.df[q] + 0.5) / (self.df[q] + 0.5) + 1.0)
            tf = freqs[q]
            score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_len / self.avgdl)))
        return score

    def tfidf_cosine_score(self, query_tokens: list, doc_idx: int) -> float:
        doc = self.doc_tokens[doc_idx]
        q_vec = {t: (1 + math.log(c)) * math.log((self.N + 1) / (self.df[t] + 1)) for t, c in Counter(query_tokens).items()}
        d_vec = {t: (1 + math.log(c)) * math.log((self.N + 1) / (self.df[t] + 1)) for t, c in Counter(doc).items()}
        dot = sum(q_vec.get(k, 0.0) * d_vec.get(k, 0.0) for k in q_vec)
        norm_q = math.sqrt(sum(v * v for v in q_vec.values()))
        norm_d = math.sqrt(sum(v * v for v in d_vec.values()))
        return dot / (norm_q * norm_d) if norm_q and norm_d else 0.0

    def hybrid_search(self, query: str, top_k: int = 3) -> list:
        """BM25 + TF-IDF Cosine Similarity ჰიბრიდული ძიება"""
        q_tokens = [w.strip(".,!?") for w in query.split()]
        results = []
        for idx in range(self.N):
            bm25 = self.bm25_score(q_tokens, idx)
            cos = self.tfidf_cosine_score(q_tokens, idx)
            hybrid = 0.6 * bm25 + 0.4 * (cos * 5.0)
            results.append((hybrid, self.documents[idx]))
        results.sort(key=lambda x: x[0], reverse=True)
        return [{"score": round(s, 4), "document": d} for s, d in results[:top_k]]

    def summarize_textrank(self, sentences: list, num_sentences: int = 2) -> str:
        """ექსტრაქციული რეზიუმირება TextRank ალგორითმით"""
        n = len(sentences)
        if n <= num_sentences:
            return " ".join(sentences)
        tokenized = [set(w.strip(".,!?") for w in s.split()) for s in sentences]
        sim_matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j and tokenized[i] and tokenized[j]:
                    overlap = len(tokenized[i] & tokenized[j])
                    sim_matrix[i][j] = overlap / (math.log(len(tokenized[i]) + 1) + math.log(len(tokenized[j]) + 1) + 0.1)
        scores = [1.0] * n
        for _ in range(15):
            new_scores = [0.15] * n
            for i in range(n):
                for j in range(n):
                    row_sum = sum(sim_matrix[j])
                    if row_sum > 0:
                        new_scores[i] += 0.85 * (sim_matrix[j][i] / row_sum) * scores[j]
            scores = new_scores
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:num_sentences]
        selected_indices = sorted(idx for idx, _ in ranked)
        return " ".join(sentences[i] for i in selected_indices)

    def answer_multihop_qa(self, question: str) -> dict:
        """მრავალნაბიჯიანი (Multi-Hop) QA და ლოგიკური დებულებების შემოწმება"""
        # ნაბიჯი 1: პირველადი ძიება
        hop1 = self.hybrid_search(question, top_k=2)
        if not hop1 or hop1[0]["score"] == 0:
            return {"question": question, "answer": "ინფორმაცია არ მოიძებნა", "hops": 1, "evidence": []}
        # ნაბიჯი 2: პირველი დოკუმენტიდან საკვანძო არსებითი სახელის ამოღება და მეორე ნაბიჯის ძიება
        first_doc = hop1[0]["document"]
        bridge_terms = [w.strip(".,!?") for w in first_doc.split() if len(w) > 4]
        hop2_query = question + " " + " ".join(bridge_terms[:2])
        hop2 = self.hybrid_search(hop2_query, top_k=2)
        evidence = list(dict.fromkeys([h["document"] for h in hop1 + hop2 if h["score"] > 0]))
        return {
            "question": question,
            "answer": evidence[0],
            "hops": 2,
            "evidence": evidence
        }
