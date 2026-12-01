import json
import string
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from tests.evals.test_transcriptions_agents import TRANSCRIPTION_OUTPUT_JSON

_GROUND_TRUTH_JSON = Path(__file__).parent / "gold" / "ground_truth.json"


def _load() -> tuple[dict, dict]:
    actual = json.loads(TRANSCRIPTION_OUTPUT_JSON.read_text())
    expected = json.loads(_GROUND_TRUTH_JSON.read_text())
    return actual, expected


def test_transcriptions_output_text_overall_quality():
    actual, expected = _load()

    total_distance = 0
    total_length = 0
    for key in expected:
        actual_transcription = _normalize(actual[key]["text"])
        expected_transcription = _normalize(expected[key]["text"])

        distance = Levenshtein.distance(expected_transcription, actual_transcription)
        total_distance += distance
        total_length += len(expected_transcription)
        print(f"{key}: {(1 - distance / len(expected_transcription)) * 100:.2f}")
        
    accuracy = (1 - total_distance / total_length) * 100
    print(f"OVERALL: {accuracy:.2f}")

    assert accuracy >= 98


def test_transcriptions_output_text_punctuation_quality():
    punct = set(string.punctuation) | {"—"}
    actual, expected = _load()

    kept = missing = added = 0
    for key in expected:
        actual_transcription = actual[key]["text"]
        expected_transcription = expected[key]["text"]

        ops = Levenshtein.editops(expected_transcription, actual_transcription)
        changed_src = {op.src_pos for op in ops if op.tag in ("delete", "replace")}
        added_dest = {op.dest_pos for op in ops if op.tag in ("insert", "replace")}

        page_kept = sum(1 for i, c in enumerate(expected_transcription) if c in punct and i not in changed_src)
        page_missing = sum(1 for i, c in enumerate(expected_transcription) if c in punct and i in changed_src)
        page_added = sum(1 for i, c in enumerate(actual_transcription) if c in punct and i in added_dest)
        kept += page_kept
        missing += page_missing
        added += page_added
        print(f"{key}: recall={page_kept / (page_kept + page_missing) * 100:.2f} "
              f"precision={page_kept / (page_kept + page_added) * 100:.2f} "
              f"added={page_added} missing={page_missing}")

    recall = kept / (kept + missing) * 100
    precision = kept / (kept + added) * 100
    print(f"OVERALL: recall={recall:.2f} precision={precision:.2f} added={added} missing={missing}")

    assert recall > 95
    assert precision > 95


def _normalize(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.splitlines() if line.strip())
