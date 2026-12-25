"""Evaluate retrieval, and answers when a Gemini key is set.

    python -m eval.run                    retrieval and answers
    python -m eval.run --retrieval-only   no LLM calls
"""
import argparse
import json
import re
import time
from datetime import date
from pathlib import Path

import chromadb

from app.assistant import Assistant, Turn, unsupported_numbers
from app.config import ROOT, Settings
from app.index import Index
from app.llm import Gemini, LLMUnavailable

from .baseline import fixed_size_chunks
from .metrics import average, is_correct, retrieval_scores, supports

HERE = Path(__file__).parent
README = ROOT / "README.md"

JUDGE_SYSTEM = """You check a support answer against the passages it cites. List each factual claim
in the answer and count how many are directly supported by the passages. Ignore greetings and
statements that information is missing. A correct calculation from passage figures is supported."""
JUDGE_SCHEMA = {
    "type": "OBJECT",
    "properties": {"claims": {"type": "INTEGER"}, "supported": {"type": "INTEGER"}},
    "required": ["claims", "supported"],
}


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def evaluate_retrieval(settings: Settings, index: Index, questions: list[dict]) -> str:
    answerable = [q for q in questions if q["evidence"] and "history" not in q]
    naive_chunks = fixed_size_chunks(settings.data_dir)
    collection = Index.build_collection(chromadb.EphemeralClient(), "fixed", naive_chunks, index.embed)
    naive = Index(naive_chunks, collection, index.embed)

    k = settings.top_k
    lines = [
        f"{len(answerable)} answerable questions, k = {k}, embedding = `{settings.embedding}`. "
        f"Fixed-size chunking gives {len(naive_chunks)} chunks, the structural parser "
        f"{len(index.chunks)}.", "",
        f"| Chunking | Search | Recall@{k} | MRR | Precision@{k} |",
        "|---|---|---|---|---|",
    ]
    for label, idx in (("Fixed 700 characters", naive), ("Structural, de-duplicated", index)):
        for mode in ("keyword", "dense", "hybrid"):
            rows = []
            for q in answerable:
                found = idx.search(q["question"], k, settings.candidates, mode)
                rows.append(retrieval_scores([h.chunk for h in found.hits], q["evidence"]))
                if idx is index and mode == "hybrid" and rows[-1]["recall"] < 1:
                    print("  missed:", q["question"])
            cells = [percent(average(rows, "recall")), f"{average(rows, 'mrr'):.3f}",
                     percent(average(rows, "precision"))]
            lines.append(f"| {label} | {mode} | {' | '.join(cells)} |")

    lines += ["", "Precision is not comparable between the two chunkings: with fixed windows, repeated "
              "copies of one FAQ each count as a relevant result.",
              "", "Best cosine similarity per question, used to choose the thresholds:", ""]
    for name, group in (("Answerable", answerable),
                        ("Unanswerable", [q for q in questions if not q["evidence"]])):
        values = sorted(index.search(q["question"], k).best_similarity for q in group)
        lines.append(f"- {name}: lowest {values[0]:.2f}, median {values[len(values) // 2]:.2f}, "
                     f"highest {values[-1]:.2f}")
    return "\n".join(lines)


def evaluate_answers(assistant: Assistant, questions: list[dict], delay: float) -> str:
    rows = []
    for n, q in enumerate(questions, start=1):
        history = [Turn(**turn) for turn in q.get("history", [])]
        for attempt in range(4):
            result = assistant.ask(q["question"], history)
            if result.status != "unavailable":
                break
            print(f"  LLM unavailable, waiting {30 * (attempt + 1)}s")
            time.sleep(30 * (attempt + 1))
        else:
            raise SystemExit("Gemini could not be reached. Nothing was saved; try again later.")

        said_something = result.status in ("answered", "partial")
        cited = [assistant.index.by_id[s["id"]] for s in result.sources]
        evidence_text = "\n".join(c.search_text for c in cited) + q["question"]
        claims = supported = 0
        if said_something:
            try:
                verdict = assistant.llm.json(
                    JUDGE_SYSTEM, f"<passages>\n{evidence_text}\n</passages>\n<answer>{result.answer}</answer>",
                    JUDGE_SCHEMA)
                claims, supported = verdict["claims"], min(verdict["supported"], verdict["claims"])
            except LLMUnavailable:
                print("  judge skipped")
        rows.append({
            "question": q["question"], "category": q["category"], "status": result.status,
            "answer": result.answer, "sources": [f"{c.doc} | {c.section}" for c in cited],
            "answerable": bool(q["evidence"]), "abstained": not said_something,
            "correct": said_something and is_correct(result.answer, q["expect"]) if q["evidence"]
            else not said_something,
            "citation_ok": bool(q["evidence"]) and any(supports(c, e) for c in cited for e in q["evidence"]),
            "numbers_ok": not unsupported_numbers(result.answer, evidence_text, q["question"]),
            "claims": claims, "supported": supported,
            "seconds": sum(result.timings_ms.values()) / 1000,
        })
        print(f"{n:2d}/{len(questions)} {'ok  ' if rows[-1]['correct'] else 'FAIL'} {q['question']}")
        time.sleep(delay)

    (HERE / "answers.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    spoken = [r for r in rows if not r["abstained"]]
    claims = sum(r["claims"] for r in spoken)
    lines = [
        "| Metric | Result | How it is measured |", "|---|---|---|",
        f"| Answer correctness | {percent(average(yes, 'correct'))} | every expected fact is in the answer ({len(yes)} questions) |",
        f"| Citation accuracy | {percent(average([r for r in yes if not r['abstained']], 'citation_ok'))} | a cited passage contains the reference evidence |",
        f"| Groundedness | {percent(sum(r['supported'] for r in spoken) / max(claims, 1))} | claims supported by the cited passages, LLM judge ({claims} claims) |",
        f"| Numbers verified | {percent(average(spoken, 'numbers_ok'))} | in the cited passages, or recalculated from the customer's own figures |",
        f"| Correct refusals | {percent(average(no, 'abstained'))} | unanswerable questions refused ({len(no)} questions) |",
        f"| Hallucination rate | {percent(1 - average(no, 'abstained'))} | unanswerable questions that got an answer |",
        f"| Wrong refusals | {percent(average(yes, 'abstained'))} | answerable questions refused |",
        f"| Median response time | {sorted(r['seconds'] for r in rows)[len(rows) // 2]:.1f} s | |",
        "", "| Question type | Correct |", "|---|---|",
    ]
    for category in dict.fromkeys(r["category"] for r in rows):
        group = [r for r in rows if r["category"] == category]
        lines.append(f"| {category.replace('_', ' ')} | {sum(r['correct'] for r in group)}/{len(group)} |")
    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        lines += ["", "Questions it got wrong:", ""]
        lines += [f"- {r['question']} ({r['status']})" for r in wrong]
    return "\n".join(lines)


def write_section(name: str, text: str) -> None:
    """Put measured results between the markers in the README, so they are never typed by hand."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    readme = README.read_text(encoding="utf-8")
    body = f"{start}\n_Measured on {date.today()}._\n\n{text}\n{end}"
    pattern = re.compile(re.escape(start) + ".*?" + re.escape(end), re.S)
    README.write_text(pattern.sub(lambda _: body, readme), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--delay", type=float, default=6, help="seconds between questions (free tier limits)")
    parser.add_argument("--no-readme", action="store_true", help="only print the results")
    args = parser.parse_args()

    settings = Settings()
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    index = Index.open(settings)
    report = evaluate_retrieval(settings, index, questions)
    print(report)
    if not args.no_readme:
        write_section("retrieval", report)

    llm = Gemini(settings)
    if args.retrieval_only or not llm.available:
        print("\nAnswer evaluation skipped" + ("" if args.retrieval_only else ": GEMINI_API_KEY is not set"))
        return
    report = evaluate_answers(Assistant(settings, index, llm), questions, args.delay)
    print("\n" + report)
    if not args.no_readme:
        write_section("answers", report)


if __name__ == "__main__":
    main()
