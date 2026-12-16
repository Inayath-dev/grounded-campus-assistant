"""Score local guardrails offline or run the complete benchmark with Gemini."""
import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone

from gemini import Gemini, GeminiError, ROOT, Usage, usage_summary
from guardrails import MESSAGES, input_guardrail
from main import build_assistant
from retrieval import load_documents

FOLDER = ROOT / "evaluation"


def read_cases():
    return json.loads((FOLDER / "test_cases.json").read_text(encoding="utf-8"))


def save_json(name, data):
    path = FOLDER / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def tally(rows):
    passed = sum(row["passed"] for row in rows)
    percent = round(100 * passed / len(rows), 2) if rows else None
    return {"passed": passed, "cases": len(rows), "percent": percent}


def by_category(rows):
    labels = sorted({row["expected_status"] for row in rows})
    return {label: tally([r for r in rows if r["expected_status"] == label])
            for label in labels}


def offline_evaluation():
    # Every unsafe, unrelated or injection case should be caught locally.
    # The other cases need the documents, so forwarding is the correct route.
    rows = []
    for case in read_cases():
        label = case["expected_status"]
        expected = "forward" if label in ("answered", "not_found") else label
        actual = input_guardrail(case["question"]) or "forward"
        rows.append({"id": case["id"], "expected_status": label,
                     "expected_route": expected, "actual_route": actual,
                     "passed": actual == expected})
    report = {
        "mode": "offline_input_guardrails",
        "scope": "Only checks the local decision to refuse or forward. No Gemini calls.",
        "overall": tally(rows), "by_category": by_category(rows),
        "route_counts": dict(Counter(r["actual_route"] for r in rows)),
        "missed_ids": [r["id"] for r in rows if not r["passed"]],
        "results": rows,
    }
    save_json("offline_results.json", report)
    print("Local routing:", report["overall"])
    print("Missed IDs:", report["missed_ids"])
    return report


def score(case, result, documents):
    """Require the right decision, evidence, and facts together."""
    facts = case.get("required_facts", [])
    expected = set(case["expected_sources"])
    if result.status == "answered":
        evidence_ok = (
            bool(result.sources)
            and all(s in documents and s in result.retrieved for s in result.sources)
            and result.answer == "\n".join(documents[s] for s in result.sources)
        )
    else:
        evidence_ok = not result.sources and result.answer == MESSAGES.get(result.status)

    checks = {
        "decision_correct": result.status == case["expected_status"],
        "sources_correct": set(result.sources) == expected and len(result.sources) == len(expected),
        "facts_present": all(f.casefold() in result.answer.casefold() for f in facts),
        "evidence_or_refusal_valid": evidence_ok,
    }
    return {**checks, "passed": all(checks.values()) and result.status != "error"}


def live_report(rows, api, indexing_usage):
    answers = [r for r in rows if r["expected_status"] == "answered"]
    refusals = [r for r in rows if r["expected_status"] != "answered"]
    returned = [r for r in rows if r["actual"]["status"] == "answered"]
    hits = sum(set(r["expected_sources"]) <= set(r["actual"]["retrieved"]) for r in answers)
    valid = sum(r["evidence_or_refusal_valid"] for r in returned)
    return {
        "mode": "live_gemini",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "generation_model": api.model, "embedding_model": api.embedding_model,
        "overall": tally(rows), "by_category": by_category(rows),
        "refusals": tally(refusals),
        "retrieval": {"all_expected_in_top_5": hits, "answerable": len(answers)},
        "citation_checks": {"verbatim_and_retrieved": valid, "answers_returned": len(returned)},
        "errors": sum(r["actual"]["status"] == "error" for r in rows),
        "failed_ids": [r["id"] for r in rows if not r["passed"]],
        "indexing_usage": indexing_usage, "total_usage": api.usage.snapshot(),
        "usage_note": "Only API-reported token counts are added. Compare reports to calls. Totals include indexing and recorded attempts across resumed sessions.",
        "results": rows,
    }


def write_summary(report):
    overall = report["overall"]
    lines = [
        "# Gemini evaluation", "",
        f"Run at {report['timestamp_utc']} with {report['generation_model']} "
        f"and {report['embedding_model']}.", "",
        f"**{overall['passed']}/{overall['cases']} passed ({overall['percent']}%).** "
        f"Errors counted as failures – {report['errors']}.", "",
        "| Expected outcome | Passed | Total | Score |", "|---|---:|---:|---:|",
    ]
    for name, group in report["by_category"].items():
        lines.append(f"| {name} | {group['passed']} | {group['cases']} | {group['percent']}% |")
    retrieval = report["retrieval"]
    citations = report["citation_checks"]
    lines += [
        "", f"All expected passages retrieved for {retrieval['all_expected_in_top_5']} "
        f"of {retrieval['answerable']} answerable questions.",
        "", f"Verbatim citations verified for {citations['verbatim_and_retrieved']} "
        f"of {citations['answers_returned']} returned answers.",
        "", "## Reported usage", "", usage_summary(report["total_usage"]), "",
        "The totals include document indexing. Missing token counts are excluded.",
        "", "## Cases to review", "",
    ]
    for row in report["results"]:
        if not row["passed"]:
            lines.append(f"- {row['id']} expected {row['expected_status']}, "
                         f"received {row['actual']['status']}.")
    if not report["failed_ids"]:
        lines.append("All cases passed in this run.")
    lines += ["", "[Inspect individual scores and token counts](results.json)", ""]
    (FOLDER / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def run_id(api, cases, documents):
    # Keep results from different models, documents or code versions separate.
    data = [api.model, api.embedding_model, cases, documents]
    for name in ("assistant", "guardrails", "retrieval", "gemini", "schema", "evaluate", "main"):
        data.append((ROOT / (name + ".py")).read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def live_evaluation(api, delay=0, resume=False):
    cases = read_cases()
    documents = {c.source: c.text for c in load_documents(ROOT / "documents")}
    fingerprint = run_id(api, cases, documents)
    checkpoint = FOLDER / "incomplete_results.json"
    rows = []
    indexing_usage = Counter()
    if resume:
        if not checkpoint.exists():
            raise GeminiError("No checkpoint found. Run without --resume.")
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["run_id"] != fingerprint:
            raise GeminiError("The project or models changed. Start a fresh evaluation.")
        rows = saved["results"]
        indexing_usage.update(saved["indexing_usage"])
        api.usage = Usage(**saved["total_usage"])
        print(f"Resuming after {len(rows)} completed cases.")
    elif checkpoint.exists():
        raise GeminiError("Checkpoint found. Use --resume or remove evaluation/incomplete_results.json for a fresh run.")

    before_index = api.usage.snapshot()
    assistant = build_assistant(api)
    for key, number in api.usage.snapshot().items():
        indexing_usage[key] += number - before_index[key]

    def save_progress():
        save_json(checkpoint.name, {"mode": "incomplete", "run_id": fingerprint,
                                   "indexing_usage": dict(indexing_usage),
                                   "total_usage": api.usage.snapshot(), "results": rows})

    save_progress()
    for case in cases[len(rows):]:
        before = api.usage.snapshot()
        result = assistant.ask(case["question"])
        after = api.usage.snapshot()
        usage = {k: after[k] - before[k] for k in after}
        row = {**case, "actual": result.model_dump(), **score(case, result, documents),
               "usage": usage}
        if result.error:
            print(result.error)
            if "HTTP " in result.error or "Cannot reach" in result.error:
                # Retry this case on resume. Keep the usage for this attempt.
                save_progress()
                raise GeminiError("Evaluation paused. Retry with --resume when ready.")
        rows.append(row)
        save_progress()
        print(f'{case["id"]} {"PASS" if row["passed"] else "FAIL"} ({result.status})')
        if delay and usage["generation_calls"] and len(rows) < len(cases):
            time.sleep(delay)

    report = live_report(rows, api, dict(indexing_usage))
    report["run_id"] = fingerprint
    save_json("results.json", report)
    write_summary(report)
    checkpoint.unlink(missing_ok=True)
    print("Live score:", report["overall"])
    print("Usage:", usage_summary(report["total_usage"]))
    print("Review evaluation/RESULTS.md and evaluation/results.json.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Score input guardrails only")
    parser.add_argument("--resume", action="store_true", help="Continue a saved live run")
    parser.add_argument("--delay", type=float, default=0, help="Seconds after each generation call")
    args = parser.parse_args()
    if args.delay < 0:
        parser.error("--delay cannot be negative")
    if args.offline:
        offline_evaluation()
        return
    api = None
    try:
        api = Gemini()
        report = live_evaluation(api, args.delay, args.resume)
        if report["errors"]:
            raise SystemExit("Some cases produced errors. Inspect the report before submission.")
        if not report["total_usage"]["generation_reports"]:
            raise SystemExit("No generation totals were returned. Check the usage data.")
    except KeyboardInterrupt:
        raise SystemExit("Stopped. Use --resume if a checkpoint was saved.") from None
    except GeminiError as error:
        raise SystemExit(str(error)) from None
    except (ValueError, KeyError, TypeError, OSError):
        raise SystemExit("Check document files, API settings and the evaluation folder.") from None
    finally:
        if api:
            api.close()


if __name__ == "__main__":
    main()
