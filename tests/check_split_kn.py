"""Verify the split-K/N price affects only the intended BF16 dot candidates."""

import json
import math
import re
import sys

import jax
import jax.numpy as jnp

from jax_iopddl import CostModel, Optimizer


def verify(model):
    def f(x, w):
        return jax.lax.dot_general(x, w, (((2,), (1,)), ((), ())))

    x = jax.ShapeDtypeStruct((2, 128, 4608), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((36864, 4608), jnp.bfloat16)

    def export(price):
        settings = model.profile
        table = settings["compiler_prices"]
        key = "XLA_AUTO_SHARDING_SPLIT_KN_RHS_NS_PER_BYTE"
        if price is None:
            table.pop(key, None)
        else:
            table[key] = price
        cm = CostModel.from_profile(settings)
        opt = Optimizer(
            cost_model=cm, memory_budget=14 << 30, crosscuts=False, refine="never"
        )
        return json.loads(opt.export(f, x, w).graph)

    a = export(None)
    b = export(0.0625)
    assert a["problem"]["edges"] == b["problem"]["edges"]
    assert a["problem"]["nodes"]["usages"] == b["problem"]["nodes"]["usages"]
    assert (
        a["reference_plan"]["strategy_names"] == b["reference_plan"]["strategy_names"]
    )
    r = b["reference_plan"]
    idx = r["opcodes"].index("dot")
    before = a["problem"]["nodes"]["costs"][idx]
    after = b["problem"]["nodes"]["costs"][idx]
    changed = 0
    for i, desc in enumerate(r["strategy_input_shardings"][idx]):
        rhs = desc.split("src=")[-1]
        tiles = re.search(r"devices=\[(\d+),(\d+)", rhs)
        split = tiles is not None and min(map(int, tiles.groups())) > 1
        if split:
            expected = 36864 * 4608 * 2 / math.prod(map(int, tiles.groups())) * 0.0625
            assert abs(after[i] - before[i] - expected) <= 1, (
                desc,
                after[i] - before[i],
                expected,
            )
            changed += 1
        else:
            assert after[i] == before[i], desc
    assert 0 < changed < len(before)
    print(
        changed,
        "split K/N candidates and",
        len(before) - changed,
        "unchanged candidates",
    )


if __name__ == "__main__":
    verify(CostModel.load(sys.argv[1]))
