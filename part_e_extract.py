import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, clean_for_prompt, parse, check
from mock_llm import mock_extract


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "clean" / "tickets.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def extract(ticket_id, text, max_attempts):
    feedback = ""
    total_prompt_chars = 0
    last_failure = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        total_prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError:
            last_failure = "parse"
            feedback = (
                "Your previous response was invalid: "
                "the response was not valid JSON."
            )
            continue

        problems = check(result)

        if problems:
            last_failure = "validation"
            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
            )
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
            "prompt_chars": total_prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_prompt_chars,
    }


def expected_issue_type(category):
    category = str(category).strip().lower()

    if category == "billing":
        return "billing"
    if category in {"router", "roaming", "sim"}:
        return "technical"
    if category == "cancellation":
        return "cancellation"
    return "other"


def main():
    tickets = pd.read_csv(DATA_FILE)
    tickets = tickets.sort_values("ticket_id").head(300).copy()

    # Prompt-cleaning measurements
    raw_texts = tickets["text"].fillna("").astype(str).tolist()
    cleaned_texts = [clean_for_prompt(text) for text in raw_texts]

    chars_before = sum(len(text) for text in raw_texts)
    chars_after = sum(len(text) for text in cleaned_texts)

    reduction_pct = (
        (chars_before - chars_after) / chars_before * 100
        if chars_before else 0
    )

    cleaning_report = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(reduction_pct, 2),
    }

    with open(OUTPUT_DIR / "prompt_cleaning.json", "w") as f:
        json.dump(cleaning_report, f, indent=4)

    # Run extraction with 1, 2 and 3 attempts
    tradeoff_rows = []
    results_for_two_attempts = []

    for max_attempts in (1, 2, 3):
        run_results = []

        for row, cleaned_text in zip(
            tickets.to_dict("records"), cleaned_texts
        ):
            result = extract(
                str(row["ticket_id"]),
                cleaned_text,
                max_attempts,
            )
            run_results.append(result)

        accepted = sum(
            result["status"] == "accepted"
            for result in run_results
        )
        rejected = len(run_results) - accepted
        total_calls = sum(
            result["attempts"] for result in run_results
        )
        prompt_chars = sum(
            result["prompt_chars"] for result in run_results
        )

        tradeoff_rows.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": round(total_calls / len(run_results), 4),
            "prompt_chars": prompt_chars,
        })

        if max_attempts == 2:
            results_for_two_attempts = run_results

    pd.DataFrame(tradeoff_rows).to_csv(
        OUTPUT_DIR / "extraction_tradeoff.csv",
        index=False,
    )

    # Save detailed results for max_attempts = 2
    detailed_columns = [
        "ticket_id",
        "status",
        "attempts",
        "failure_reason",
        "issue_type",
        "urgency",
    ]

    pd.DataFrame(results_for_two_attempts)[
        detailed_columns
    ].to_csv(
        OUTPUT_DIR / "extraction_results.csv",
        index=False,
    )

    # Measure issue-type agreement for accepted extractions
    source_categories = tickets.set_index("ticket_id")["category"].to_dict()

    accepted_results = [
        result for result in results_for_two_attempts
        if result["status"] == "accepted"
    ]

    agreements = 0

    for result in accepted_results:
        expected = expected_issue_type(
            source_categories[result["ticket_id"]]
        )
        if result["issue_type"] == expected:
            agreements += 1

    agreement_rate = (
        agreements / len(accepted_results)
        if accepted_results else 0
    )

    quality_report = {
        "accepted": len(accepted_results),
        "issue_type_agreement": round(agreement_rate, 4),
    }

    with open(OUTPUT_DIR / "extraction_quality.json", "w") as f:
        json.dump(quality_report, f, indent=4)

    print("\nPART E1 COMPLETED")
    print("\nExtraction trade-off:")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))

    print("\nPrompt cleaning:")
    print(json.dumps(cleaning_report, indent=4))

    print("\nExtraction quality:")
    print(json.dumps(quality_report, indent=4))


if __name__ == "__main__":
    main()