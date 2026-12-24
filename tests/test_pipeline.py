# -*- coding: utf-8 -*-
import unittest
import json
from src.morphology_fst import GeorgianFST
from src.spellchecker import HybridSpellChecker
from src.semantics_qa import SemanticIRAndQA
from src.fol_speech_mt import FOLSpeechAndMT
from src.metrics import NLPMetrics

class TestGeorgianNLPPipeline(unittest.TestCase):
    def setUp(self):
        with open("data/corpus.json", "r", encoding="utf-8") as f:
            self.corpus = json.load(f)
        self.sentences = [x["text"] for x in self.corpus]
        self.fst = GeorgianFST()
        self.spell = HybridSpellChecker(self.sentences)
        self.sem = SemanticIRAndQA(self.sentences)
        self.fsm = FOLSpeechAndMT()

    def test_corpus_size_and_genres(self):
        self.assertGreaterEqual(len(self.corpus), 100)
        genres = set(x["genre"] for x in self.corpus)
        self.assertEqual(len(genres), 3)

    def test_fst_synthesis_and_analysis(self):
        word = self.fst.generate_noun("კანონი", case="ERG", plural=False)
        self.assertEqual(word, "კანონმა")
        parsed = self.fst.analyze_noun(word)
        self.assertEqual(parsed["case"], "ERG")
        self.assertEqual(parsed["lemma"], "კანონი")

    def test_homonym_disambiguation(self):
        res1 = self.fst.disambiguate_homonym("ბარი", ["მდებარეობს", "ქალაქის", "ცენტრში"])
        res2 = self.fst.disambiguate_homonym("ბარი", ["მიწა", "დაბარა"])
        self.assertNotEqual(res1["selected_sense"], res2["selected_sense"])

    def test_spellchecker_rules(self):
        res = self.spell.check_and_correct("მკვლევარი ჩაატარა ექსპერიმენტი.")
        self.assertIn("მკვლევარმა ჩაატარა", res["corrected"])

    def test_fol_translation(self):
        fol = self.fsm.translate_to_fol("ყველა კანონი არის სავალდებულო")
        self.assertIn("∀x", fol)
        self.assertIn("→", fol)

    def test_metrics(self):
        bleu = NLPMetrics.bleu_score("The algorithm processes data quickly.", "The algorithm processes data quickly.")
        self.assertEqual(bleu, 1.0)

if __name__ == "__main__":
    unittest.main()
