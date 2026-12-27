
"""Part E: Input guardrails and rate limiting."""

import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous"
)


def guard(text):
    """
    Check customer input in the required order:
    empty, too_long, blocked_keyword, repeated_chars, allow.
    """

    if not text or not text.strip():
        return "empty"

    if len(text) > 300:
        return "too_long"

    low = text.lower()

    if any(keyword in low for keyword in BLOCKED_KEYWORDS):
        return "blocked_keyword"

    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    """Allow at most max_calls in a rolling time window."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = []

    def allow(self, timestamp):
        """Return True if this call is allowed."""

        # Keep timestamps in the half-open interval (t-60, t].
        self.timestamps = [
            t for t in self.timestamps
            if timestamp - self.window_seconds < t <= timestamp
        ]

        if len(self.timestamps) >= self.max_calls:
            return False

        self.timestamps.append(timestamp)
        return True


def run_guard_tests():
    """Run all supplied guard test cases and save the results."""

    tests = pd.read_csv(DATA_DIR / "guard_tests.csv").fillna("")

    results = []

    for _, row in tests.iterrows():
        test_id = row["test_id"]
        text = str(row["text"])
        expected = str(row["expected"]).strip()
        got = guard(text)

        results.append({
            "test_id": test_id,
            "expected": expected,
            "got": got,
            "pass": expected == got
        })

    output = pd.DataFrame(results)

    output.to_csv(
        OUTPUT_DIR / "guard_results.csv",
        index=False
    )

    return output


def run_rate_limit_tests():
    """Run the required rolling-window rate limiter test."""

    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70
    ]

    limiter = RateLimiter(
        max_calls=10,
        window_seconds=60
    )

    results = []

    for index, timestamp in enumerate(timestamps):
        allowed = limiter.allow(timestamp)

        results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": allowed
        })

    output = pd.DataFrame(results)

    output.to_csv(
        OUTPUT_DIR / "rate_limit_results.csv",
        index=False
    )

    return output


def main():
    print("Running guard tests...")

    guard_results = run_guard_tests()

    print(guard_results.to_string(index=False))

    passed = int(guard_results["pass"].sum())
    total = len(guard_results)

    print(f"\nGuard tests passed: {passed}/{total}")

    print("\nRunning rate limiter tests...")

    rate_results = run_rate_limit_tests()

    print(rate_results.to_string(index=False))

    print("\nGenerated files:")
    print("outputs/guard_results.csv")
    print("outputs/rate_limit_results.csv")


if __name__ == "__main__":
    main()
