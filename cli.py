"""CLI for querying the AeroVantage X9 Technical Manual Assistant."""

import argparse
import json
import sys

from assistant import answer

ASSESSMENT_QUESTIONS = [
    "What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller?",
    "Can the AeroVantage X9 be used for underwater sonar mapping at a depth of 50 metres?",
    "At what minimum per-cell voltage, in volts, does the X9 trigger a forced emergency Return-to-Home (RTH) landing?",
    "What is the maximum sustained wind speed at which the X9 is certified to operate safely?",
    "Who is the current Chief Executive Officer of DJI Innovations?",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Query the AeroVantage X9 Technical Manual Assistant."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "-q",
        "--question",
        type=str,
        help="Ask a single question against the ingested manual.",
    )
    group.add_argument(
        "--eval",
        action="store_true",
        help="Run all five assessment questions through answer().",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw JSON output.",
    )
    args = parser.parse_args()

    try:
        if args.question:
            result = answer(args.question)
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                print(f"Question: {args.question}")
                print(f"Answer:   {result['answer']}")
                print(f"Sources:  {result['sources']}")
            return 0

        results = []
        for idx, q in enumerate(ASSESSMENT_QUESTIONS, start=1):
            res = answer(q)
            results.append({"id": f"Q{idx}", "question": q, **res})
            if not args.json:
                print(f"=== Q{idx} ===")
                print(f"Question: {q}")
                print(f"Answer:   {res['answer']}")
                print(f"Sources:  {res['sources']}\n")

        if args.json:
            print(json.dumps(results, indent=2))
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
