"""A new task needs no full rescore, any other change to the scorer does."""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from same_scoring import same  # noqa: E402

SCORER = os.path.join(REPO, "eval", "scorer.py")


def _changed(tmp_path, old, new):
    code = open(SCORER).read()
    assert old in code
    path = tmp_path / "scorer.py"
    path.write_text(code.replace(old, new, 1))
    return str(path)


def test_new_task_dataset_or_comment_is_the_same(tmp_path):
    for old, new in (('TASK_TYPE = {', 'TASK_TYPE = {"new_task": "regression", '), ('choices=["NKI", ', 'choices=["NEW", "NKI", '),
                     ("SEEDS = [", "# a comment\nSEEDS = [")):
        assert same(SCORER, _changed(tmp_path, old, new))


def test_everything_else_is_not(tmp_path):
    for old, new in (("SEEDS = [0,", "SEEDS = [7,"), ("max_depth=6", "max_depth=7"), ('"age": "regression"', '"age": "classification"'),
                     ('"handedness": "classification", ', ""), ("test_size=0.1", "test_size=0.2")):
        assert not same(SCORER, _changed(tmp_path, old, new))
