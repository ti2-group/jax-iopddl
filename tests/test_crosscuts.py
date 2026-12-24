"""Small contest instances with independently enumerable optima."""

import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

from check_builtin_cpsat import evaluate
from jax_iopddl.crosscuts import _apply, match
from test_solver_protocol import run

HARD = 10**18


def example():
    return {
        "reference_plan": {
            "follow": [-1, -1, -1],
            "opcodes": ["dot", "dot", "parameter"],
            "strategy_names": [["A", "B"], ["A", "B"], ["A", "B"]],
            "strategy_input_shardings": [
                [f"src={i}:[A]", f"src={i}:[B]"] for i in range(3)
            ],
        },
        "problem": {
            "name": "repeated",
            "nodes": {
                "intervals": [[0, 1], [1, 2], [0, 2]],
                "costs": [[0, 3], [5, 0], [0, 2]],
                "usages": [[4, 1], [4, 1], [2, 1]],
            },
            "edges": {
                "nodes": [[0, 2], [1, 2]],
                "costs": [[0, 0, 0, HARD], [0, 0, 0, HARD]],
            },
            "usage_limit": 6,
        },
    }


ROLES = {0: (0, "q"), 1: (2, "q")}


class CrosscutTests(unittest.TestCase):
    def test_exact(self):
        doc = example()
        self.assertEqual(match(doc, ROLES), [])
        doc["problem"]["nodes"]["costs"][1] = [0, 3]
        self.assertEqual(match(doc, ROLES), [(0, 1)])
        doc["problem"]["edges"]["costs"][1][0] = 1
        self.assertEqual(match(doc, ROLES), [])
        self.assertEqual(match(doc, ROLES, mode="relaxed"), [(0, 1)])

    def test_ambiguity_and_domains(self):
        doc = example()
        roles = {0: (0, "q"), 1: (1, "q")}
        self.assertEqual(match(doc, roles, mode="relaxed"), [])
        self.assertEqual(match(doc, roles, mode="relaxed", period=1), [(0, 1)])
        self.assertEqual(match(doc, {0: (0, "q"), 1: (0, "q")}, mode="relaxed"), [])
        ref = doc["reference_plan"]
        ref["follow"][1] = 0
        self.assertEqual(match(doc, ROLES, mode="relaxed"), [])
        ref["follow"][1] = -1
        ref["strategy_input_shardings"][1].reverse()
        self.assertEqual(match(doc, ROLES, mode="relaxed"), [])

    def test_exhaustive(self):
        p = example()["problem"]
        with tempfile.TemporaryDirectory() as work:
            for tied, expected in [
                (False, (0, 6, (0, 1, 0))),
                (True, (3, 3, (1, 1, 0))),
            ]:
                if tied:
                    doc = example()
                    doc["reference_plan"]["initial_solution"] = [0, 1, 0]
                    _apply(doc, match(doc, ROLES, mode="relaxed"))
                    self.assertNotIn("initial_solution", doc["reference_plan"])
                    p = doc["problem"]
                scores = [
                    (*value, plan)
                    for plan in itertools.product(range(2), repeat=3)
                    if (value := evaluate(p, plan)) is not None
                ]
                self.assertEqual(min(scores), expected)
                path = Path(work) / "input.json"
                path.write_text(json.dumps({"problem": p}))
                for binary in BINARIES:
                    result = run(binary, path)
                    self.assertEqual(
                        (
                            int(result["objective"]),
                            result["max_usage"],
                            tuple(result["strategies"]),
                        ),
                        expected,
                    )


BINARIES = []
if __name__ == "__main__":
    BINARIES = [Path(p).resolve() for p in sys.argv[1:]]
    unittest.main(argv=sys.argv[:1])
