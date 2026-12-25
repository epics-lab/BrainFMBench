#!/usr/bin/env python3
"""Tell the score workflow if two versions of eval/scorer.py give the same scores for every task they share.

    python scripts/same_scoring.py before.py after.py

Exits with 0 when the only difference in the code is new entries in TASK_TYPE or new dataset names in the
command line choices. Comments and formatting don't count. Anything else exits with 1, which means a full rescore.
"""
import ast
import sys


def parts(path):
    """The code without TASK_TYPE and the dataset choices, and TASK_TYPE itself."""
    tree, types = ast.parse(open(path).read()), {}
    for node in list(tree.body):
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["TASK_TYPE"]:
            types = ast.literal_eval(node.value)
            tree.body.remove(node)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args and getattr(node.args[0], "value", None) == "--dataset":
            node.keywords = [k for k in node.keywords if k.arg != "choices"]
    return ast.dump(tree), types


def same(before, after):
    (code, old), (new_code, new) = parts(before), parts(after)
    return code == new_code and all(new.get(task) == kind for task, kind in old.items())


if __name__ == "__main__":
    ok = same(*sys.argv[1:3])
    print("same scores for every existing task" if ok else "the scoring code changed")
    sys.exit(0 if ok else 1)
