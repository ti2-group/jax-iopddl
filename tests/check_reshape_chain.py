"""Offline compiler regression. Supply a calibrated 2 x 4 V100 cost model."""

import argparse
import json

import jax
import jax.numpy as jnp

from jax_iopddl import CostModel, Optimizer
from jax_iopddl.staged import INFINITY


def export(model, enabled, keep_reshape):
    def projection(activation, weight):
        x = jnp.where(activation > 0, activation, 0).reshape((4096, 4608))
        product = jax.lax.dot_general(x, weight, (((1,), (1,)), ((), ())))
        return (product, x) if keep_reshape else product

    prices = dict(model.profile["compiler_prices"],
                  XLA_AUTO_SHARDING_PRICE_RESHAPE_CHAINS=int(enabled))
    configured = CostModel.from_profile(dict(model.profile, compiler_prices=prices))
    optimizer = Optimizer(cost_model=configured, memory_budget=14 << 30,
                          refine="never", crosscuts=False)
    x = jax.ShapeDtypeStruct((1, 4096, 4608), jnp.bfloat16)
    weight = jax.ShapeDtypeStruct((36864, 4608), jnp.bfloat16)
    return json.loads(optimizer.export(projection, x, weight).graph)


def check(model, keep_reshape):
    before = export(model, False, keep_reshape)
    after = export(model, True, keep_reshape)
    ref = after["reference_plan"]
    assert before["reference_plan"] == ref
    old = before["problem"]["edges"]
    new = after["problem"]["edges"]
    assert old["nodes"] == new["nodes"]
    assert before["problem"]["nodes"] == after["problem"]["nodes"]
    changed = 0
    for (a, b), first, second in zip(old["nodes"], old["costs"], new["costs"], strict=True):
        if first == second:
            continue
        assert ref["opcodes"][a] == "reshape" and ref["opcodes"][b] == "dot"
        for index, (previous, revised) in enumerate(zip(first, second, strict=True)):
            if previous == revised:
                continue
            i, j = divmod(index, len(ref["strategy_names"][b]))
            desc = ref["strategy_input_shardings"][b][j]
            assert f"src={a}:[{{replicated}}]" in desc and "allreduce" not in desc
            assert ref["strategy_names"][a][i] != "{replicated}"
            assert previous < INFINITY <= revised
            changed += 1
    assert (changed == 0) == keep_reshape
    print(f"keep_reshape={keep_reshape} changed_pairs={changed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    args = parser.parse_args()
    model = CostModel.load(args.model)
    assert tuple(model.mesh) == (2, 4)
    check(model, False)
    check(model, True)
