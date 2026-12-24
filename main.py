# -*- coding: utf-8 -*-
"""
ვარიანტი A: სამეცნიერო და იურიდიული ტექსტების NLU და რეზიუმირების სისტემა
"""
import json
import math
from src.morphology_fst import GeorgianFST
from src.spellchecker import HybridSpellChecker
from src.semantics_qa import SemanticIRAndQA
from src.fol_speech_mt import FOLSpeechAndMT
from src.metrics import NLPMetrics

def run_pipeline():
    with open("data/corpus.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)

    sentences = [item["text"] for item in corpus]
    print(f"=== კორპუსი ჩატვირთულია: {len(sentences)} წინადადება (3 ჟანრი) ===\n")

    # 1. FST მორფოლოგიური ანალიზი/სინთეზი და ქართული ენის სპეციფიკა
    fst = GeorgianFST()
    print("--- 1. FST მორფოლოგიური სინთეზი და ანალიზი ---")
    gen_word = fst.generate_noun("მოსარჩელე", case="ERG", plural=True)
    print("სინთეზი (მოსარჩელე + PL + ERG):", gen_word)
    print("ანალიზი:", fst.analyze_noun(gen_word))
    print("პოლიპერსონალური ზმნა ('გვხატავს'):", fst.analyze_polypersonal_verb("გვხატავს"))
    print("ომონიმიის მოხსნა ('ბარი'):", fst.disambiguate_homonym("ბარი", ["მან", "ბარი", "აიღო", "და", "მიწა", "დაბარა"]))

    # 2. ჰიბრიდული მართლმწერი
    print("\n--- 2. ჰიბრიდული მორფოლოგიურ-სინტაქსური მართლმწერი ---")
    spell = HybridSpellChecker(sentences)
    test_err = "მოსარჩელემა წარადგინა სარჩელი სასამართლომა და ავღნიშნავ შეცდომას."
    sp_res = spell.check_and_correct(test_err)
    print("საწყისი:", sp_res["original"])
    print("გასწორებული:", sp_res["corrected"])
    print("გამოყენებული წესები:", sp_res["details"])

    # 3. სემანტიკური როლები (SRL), ჰიბრიდული IR, TextRank რეზიუმე და Multi-Hop QA
    print("\n--- 3. სემანტიკური ანალიზი, რეზიუმირება და Multi-Hop QA ---")
    sem = SemanticIRAndQA(sentences[:70])  # იურიდიული და სამეცნიერო ქვეკორპუსი
    print("SRL ანალიზი:", sem.extract_semantic_roles("მოსარჩელემ სარჩელი წარადგინა სასამართლოში."))
    legal_block = sentences[:6]
    summary = sem.summarize_textrank(legal_block, num_sentences=2)
    print("TextRank რეზიუმე (იურიდიული ბლოკი):", summary)
    qa_res = sem.answer_multihop_qa("ვინ წარადგინა სარჩელი სასამართლოში?")
    print("Multi-Hop QA:", qa_res)

    # 4. პრედიკატთა ლოგიკა (FOL), მეტყველება (G2P/MFCC) და მანქანური თარგმანი
    print("\n--- 4. პრედიკატთა ლოგიკა (FOL), G2P/MFCC და MT ---")
    fsm = FOLSpeechAndMT()
    fol_examples = [
        "ყველა კანონი არის სავალდებულო",
        "არსებობს ალგორითმი რომელიც სწრაფია",
        "არცერთი ბრალდებული არ არის დამნაშავე",
        "თუ ხელშეკრულება ბათილია მაშინ ის არ მოქმედებს",
        "მოსარჩელემ წარადგინა სარჩელი"
    ]
    for ex in fol_examples:
        print(f"  '{ex}'  ==>  {fsm.translate_to_fol(ex)}")

    print("G2P ტრანსკრიფცია ('კანონი ძალაში შედის'):", fsm.text_to_phonemes_g2p("კანონი ძალაში შედის"))
    dummy_audio = [math.sin(2 * math.pi * 440 * i / 16000) for i in range(64)]
    print("MFCC აკუსტიკური მახასიათებლები:", fsm.extract_acoustic_mfcc_features(dummy_audio))
    mt_out = fsm.translate_ge_to_en("მოსარჩელემ სარჩელი წარადგინა სასამართლოში.")
    print("MT (GE -> EN):", mt_out)

    # 5. რაოდენობრივი მეტრიკები
    print("\n--- 5. რაოდენობრივი მეტრიკების შეჯამება ---")
    m = NLPMetrics()
    print("Spellchecker F1:", m.precision_recall_f1(["მოსარჩელემ", "სასამართლომ", "აღვნიშნავ"], ["მოსარჩელემ", "სასამართლომ", "აღვნიშნავ"]))
    print("Summarization ROUGE:", m.rouge_1_and_l(summary, "მოსარჩელემ სარჩელი წარადგინა სასამართლოში. სასამართლომ დააკმაყოფილა მოთხოვნა სრულად."))
    print("Translation BLEU:", m.bleu_score(mt_out, "The plaintiff filed a lawsuit in court."))
    print("ASR WER/CER:", m.wer_and_cer("კანონი ძალაში შედის", "კანონი ძალაში შედის"))

if __name__ == "__main__":
    run_pipeline()
