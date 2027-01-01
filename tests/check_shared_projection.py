"""Test joint pricing on a wide BF16 projection with a low-rank adapter."""

import json
import sys

import jax
import jax.numpy as jnp

from jax_iopddl import CostModel, Optimizer


def verify(model):
    def f(x, weight, adapter):
        return x @ weight.T, x @ adapter

    inputs = [
        jax.ShapeDtypeStruct(shape, jnp.bfloat16)
        for shape in [(2, 128, 36864), (4608, 36864), (36864, 16)]
    ]

    def export(flat, host):
        profile = model.profile
        for group, price in (("FLAT", flat), ("HOST", host)):
            profile["compiler_prices"][f"XLA_AUTO_SHARDING_SHARED_K_{group}_NS_PER_BYTE"] = price
        opt = Optimizer(cost_model=CostModel.from_profile(profile),
                        memory_budget=14 << 30, crosscuts=False, refine="never")
        return json.loads(opt.export(f, *inputs).graph)

    base = export(0, 0)
    priced = export(0.125, 0.25)
    assert base["problem"]["nodes"] == priced["problem"]["nodes"]
    ref = priced["reference_plan"]
    a, b = [i for i, op in enumerate(ref["opcodes"]) if op == "dot"]
    edges = priced["problem"]["edges"]
    assert priced["reference_plan"]["strategy_names"] == base["reference_plan"]["strategy_names"]
    assert [a, b] not in base["problem"]["edges"]["nodes"]
    costs = edges["costs"][edges["nodes"].index([a, b])]
    expected = []
    for wide in ref["strategy_input_shardings"][a]:
        rhs = wide.split("src=")[-1]
        rate = 0
        if "[8,1]" in rhs:
            rate = 0.125
        if "[2,1,4]" in rhs and "last_tile_dim_replicate" in rhs and "[1,1,2,4]" not in wide:
            rate = 0.25
        for peer in ref["strategy_input_shardings"][b]:
            tiled = any(t in peer for t in ("[2,4,1]", "[4,2,1]", "[1,8,1]", "[8,1,1]"))
            expected.append(int(2 * 36864 * 4608 * rate) if tiled and "{replicated}" in peer else 0)
    assert set(expected) == {0, 42467328, 84934656}
    assert costs == expected
    print("verified shared projection prices", len(costs), "strategy pairs")


if __name__ == "__main__":
    verify(CostModel.load(sys.argv[1]))
