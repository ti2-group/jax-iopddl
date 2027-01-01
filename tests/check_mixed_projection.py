"""Check the mixed K/N cost on a host-by-local 2x4 device mesh."""

import json
import sys
import jax
import jax.numpy as jnp
from jax_iopddl import CostModel, Optimizer


def verify(model):
    def export(host, replicated, contracting, output, shared):
        def step(x, w, a):
            y = x @ w.T
            return (y, x @ a) if shared else (y, a)

        settings = model.profile
        for field, rate in [("HOST", host), ("REPLICATED", replicated)]:
            settings["compiler_prices"][
                f"XLA_AUTO_SHARDING_MIXED_K_{field}_NS_PER_BYTE"
            ] = rate
        opt = Optimizer(cost_model=CostModel.from_profile(settings),
                        memory_budget=14 << 30, crosscuts=False, refine="never")
        args = [jax.ShapeDtypeStruct(shape, jnp.bfloat16)
                for shape in [(2, 128, contracting), (output, contracting), (contracting, 16)]]
        return json.loads(opt.export(step, *args).graph)

    for k, n in [(36864, 4608), (4608, 36864)]:
        for shared in (False, True):
            old = export(0, 0, k, n, shared)
            new = export(.125, .0625, k, n, shared)
            assert old["problem"]["nodes"] == new["problem"]["nodes"]
            ref = new["reference_plan"]
            dot = ref["opcodes"].index("dot")
            a, b = old["problem"]["edges"], new["problem"]["edges"]
            assert a["nodes"] == b["nodes"]
            changes = set()
            for (i,j), before, after in zip(a["nodes"], a["costs"], b["costs"]):
                for idx,(v,w) in enumerate(zip(before, after)):
                    if v == w:
                        continue
                    assert j == dot and shared
                    ii, jj = divmod(idx, len(ref["strategy_names"][j]))
                    src = ref["strategy_names"][i][ii]
                    rhs = ref["strategy_input_shardings"][j][jj].split("src=")[-1]
                    assert "[2,4]<=[8]" in rhs
                    assert "[1,4,2]" not in src and "[1,1,8]" not in src
                    rate = .0625 if "replicated" in src else .125
                    assert abs(w-v - rate * 2*k*n/4) <= 1
                    changes.add(rate)
            assert changes == ({.125, .0625} if shared else set())


if __name__ == "__main__":
    verify(CostModel.load(sys.argv[1]))
