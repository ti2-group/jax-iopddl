"""Two-GPU check of automatic crosscut generation on the installed API."""

import json
from pathlib import Path
import tempfile

import jax_iopddl as io
import numpy as np


def repeat(x, model_layers_0_kernel, model_layers_2_kernel):
    return x @ model_layers_0_kernel + x @ model_layers_2_kernel


def check(work):
    x = np.ones((32, 256), np.float32)
    w = np.ones((256, 512), np.float32)
    original = io.Optimizer((2,), timeout=3, refine="never")
    assert original.crosscuts is False
    for mode in (True, "relaxed", "combined"):
        directory = work / str(mode)
        optimizer = original.replace(crosscuts=mode, dump_dir=directory)
        plan = optimizer.compile(repeat, x, w, w)
        np.testing.assert_allclose(np.asarray(plan(x, w, w)), 512.0)
        audit = json.loads((directory / "crosscuts.json").read_text())
        assert audit["mode"] == ("exact" if mode is True else mode)
        assert plan.crosscut_count == len(audit["links"]) == 1, audit
        choices = json.loads((directory / "solution.json").read_text())["strategies"]
        assert all(choices[a] == choices[b] for a, b in audit["links"])
        print(optimizer.crosscuts, plan.crosscut_count, choices)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(Path(work))
