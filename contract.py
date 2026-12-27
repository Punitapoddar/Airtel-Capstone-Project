
import json
import re


# One contract definition used by both prompt and validation
CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "One sentence"
    },
    "customer_name": {
        "type": ["string", "null"]
    },
    "product": {
        "type": ["string", "null"]
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": ["number", "null"]
    }
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    contract_json = json.dumps(CONTRACT, indent=2)

    parts = [
        "Extract the customer ticket information.",
        "Write only valid JSON following this contract:",
        contract_json
    ]

    if feedback:
        parts.append(feedback)

    parts.append("MESSAGE: " + clean_for_prompt(text))

    return "\n".join(parts)


def parse(raw):
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("parse: invalid JSON response") from exc

    if not isinstance(result, dict):
        raise ValueError("parse: response must be a JSON object")

    return result


def check(result):
    problems = []

    for key, rule in CONTRACT.items():

        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        value = result[key]
        expected = rule["type"]

        if isinstance(expected, list):
            valid = (
                (value is None and "null" in expected)
                or
                (isinstance(value, str) and "string" in expected)
                or
                (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and "number" in expected
                )
            )
        elif expected == "boolean":
            valid = isinstance(value, bool)
        else:
            valid = isinstance(value, str)

        if not valid:
            problems.append(f"wrong type: {key}")
            continue

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"invalid value: {key}")

        if key == "reasoning" and isinstance(value, str):
            sentences = [
                s for s in re.split(r"[.!?]+", value.strip()) if s.strip()
            ]
            if len(sentences) != 1:
                problems.append("reasoning must be one sentence")

    return problems
