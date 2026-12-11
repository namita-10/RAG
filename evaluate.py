"""Evaluate retrieval and answer quality on test_questions.json.

Metrics
  - Retrieval hit@k : was the expected source file among the retrieved chunks?
  - Keyword score   : fraction of expected keywords present in the answer.
  - (optional) LLM judge 1-5 with --judge, comparing answer to expected_answer.

Run:  python evaluate.py [--judge]
"""
import argparse
import json
import re

import ollama
import pandas as pd

import config
from rag import RAGPipeline


def judge(question, expected, got) -> int:
    prompt = (
        "Rate how well the candidate answer matches the reference answer on a 1-5 scale "
        "(5 = same meaning, 1 = wrong or unrelated). Reply with only the number.\n\n"
        f"Question: {question}\nReference: {expected}\nCandidate: {got}\nScore:"
    )
    out = ollama.chat(model=config.LLM_MODEL, messages=[{"role": "user", "content": prompt}],
                      options={"temperature": 0})["message"]["content"]
    m = re.search(r"[1-5]", out)
    return int(m.group()) if m else 0


def main(use_judge: bool):
    with open("test_questions.json", encoding="utf-8") as f:
        tests = json.load(f)

    rag = RAGPipeline()
    rows = []
    for t in tests:
        result = rag.answer(t["question"])
        sources = {s["source"] for s in result["sources"]}
        kws = t.get("keywords", [])
        kw_score = (
            sum(k.lower() in result["answer"].lower() for k in kws) / len(kws) if kws else None
        )
        row = {
            "question": t["question"],
            "retrieval_hit": t.get("expected_source") in sources,
            "keyword_score": kw_score,
            "answer": result["answer"],
        }
        if use_judge:
            row["judge_score"] = judge(t["question"], t["expected_answer"], result["answer"])
        rows.append(row)
        print(f"✓ {t['question'][:70]}")

    df = pd.DataFrame(rows)
    df.to_csv("eval_results.csv", index=False)
    print("\n=== Summary ===")
    print(f"Retrieval hit@{config.TOP_K}: {df['retrieval_hit'].mean():.0%}")
    if df["keyword_score"].notna().any():
        print(f"Avg keyword score:   {df['keyword_score'].mean():.2f}")
    if use_judge:
        print(f"Avg judge score:     {df['judge_score'].mean():.2f} / 5")
    print("Details saved to eval_results.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true", help="also use the local LLM as a judge")
    main(ap.parse_args().judge)