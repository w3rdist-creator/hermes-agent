import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evals.compaction.runner import question_cache_key


def test_question_cache_key_is_stable_for_same_slice():
    messages = [{"role": "user", "content": "alpha"}]
    assert question_cache_key(messages, 200_000, 5) == question_cache_key(
        messages, 200_000, 5
    )


def test_question_cache_key_changes_with_slice_or_rubric():
    messages = [{"role": "user", "content": "alpha"}]
    base = question_cache_key(messages, 200_000, 5)
    assert base != question_cache_key(messages, 199_999, 5)
    assert base != question_cache_key(messages, 200_000, 6)
    assert base != question_cache_key(
        [{"role": "user", "content": "beta"}], 200_000, 5
    )
