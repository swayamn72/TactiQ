"""Walk through a fictional playtest or read locally exported responses."""

import argparse
import json
from collections import Counter
from pathlib import Path

from playtest import PlaytestSession, Response
from review_scenario import practice_cases
from arena import Arena
from round_review import BRANCHES, compare, review

LABELS = {
    "commit-a": "Commit A", "commit-b": "Commit B", "hold": "Hold, then decide",
    "scout-a": "Scout A, then decide", "scout-b": "Scout B, then decide",
}


def read_exports(paths: list[Path]) -> dict[str, dict[str, Response]]:
    sessions: dict[str, dict[str, Response]] = {}
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or data.get("schema_version") != 1:
                raise ValueError("expected a version 1 TactiQ export")
            session_id = data.get("session_id")
            if not isinstance(session_id, str) or not session_id.strip():
                raise ValueError("a session ID is required")
            if session_id == "demo" or data.get("response_source") == "illustrative example":
                raise ValueError("worked-example responses cannot be included in the playtest summary")
            rows = data.get("responses")
            if not isinstance(rows, list):
                raise ValueError("responses must be a list")
            responses = sessions.setdefault(session_id, {})
            for row in rows:
                keys = ("scenario", "call_before", "reason_before", "call_after", "reason_after")
                if not isinstance(row, dict) or any(not isinstance(row.get(key), str) for key in keys):
                    raise ValueError("each response must contain both calls and their written reasons")
                friction = row.get("friction", "")
                if not isinstance(friction, str):
                    raise ValueError("feedback must be text")
                response = Response(*(row[key] for key in keys), friction)
                previous = responses.get(response.scenario)
                if previous is not None and previous != response:
                    raise ValueError("conflicting responses for the same session and scenario")
                responses[response.scenario] = response
        except (OSError, UnicodeError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error
    return sessions


def quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def show_responses(sessions: dict[str, dict[str, Response]]) -> None:
    records = [response for responses in sessions.values() for response in responses.values()]
    changed = sum(response.call_before != response.call_after for response in records)
    feedback = sum(bool(response.friction.strip()) for response in records)
    print(f"{len(sessions)} sessions | {len(records)} responses | {changed} changed calls | {feedback} feedback notes")
    for scenario, count in Counter(record.scenario for record in records).items():
        print(f"  {quote(scenario)}: {count} responses")
    for session_id, responses in sessions.items():
        print(f"\nSession {quote(session_id)}")
        for item in responses.values():
            print(f"  {quote(item.scenario)}")
            print(f"    Before: {LABELS[item.call_before]} | {quote(item.reason_before)}")
            print(f"    After:  {LABELS[item.call_after]} | {quote(item.reason_after)}")
            if item.friction:
                print(f"    Feedback: {quote(item.friction)}")


def demo() -> None:
    case, arena, seed, rounds = practice_cases()[0], Arena(), 9000, 100
    example = Response(
        case.title, "commit-a", "A is closer.", "commit-a",
        "The team ran out of time in this replay. I would still choose A, but I want to compare the route times.",
        "I would like the two route times shown side by side.",
    )
    print("WORKED EXAMPLE: the two reasons below were written for this demo.")
    obs = case.start(seed, arena).observe()
    print(f"1. Briefing shown by TactiQ: {case.start_zone}, {obs.time_left} ticks remaining.")
    print(f"2. Example player clicks {LABELS[example.call_before]} and types {quote(example.reason_before)}")
    frames = review(case.start(seed, arena), BRANCHES[example.call_before])
    print(f"3. TactiQ simulates one replay: {frames[-1].winner} won by {frames[-1].reason}.")
    print(f"   It also compares {rounds} simulated rounds per call under the uniform defender assumption:")
    for call, outcome in compare(case, arena, seed, rounds, reference=example.call_before).items():
        print(f"   {LABELS[call]:<21} {outcome.wins}/{rounds} attacker wins")
    print(f"4. Example player keeps {LABELS[example.call_after]} and types {quote(example.reason_after)}")
    print("5. The export saves the player's words alongside their two calls:")
    session = PlaytestSession(seed, rounds, arena.contact_probability, arena.holding_advantage, "demo")
    session.add(example)
    print(json.dumps({**json.loads(session.export()), "response_source": "illustrative example"},
                     ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, nargs="*")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo and not args.exports:
        demo()
    elif args.exports and not args.demo:
        try:
            show_responses(read_exports(args.exports))
        except ValueError as error:
            parser.error(str(error))
    else:
        parser.error("choose --demo or supply one or more exported JSON files")


if __name__ == "__main__":
    main()
