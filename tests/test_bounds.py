"""Smoke test the installed extension without fetching any contest inputs."""

if __name__ == "__main__":
    import _toulbar

    # The cheapest unconstrained pair costs 3. It exceeds the hard capacity.
    # The best feasible pair costs 7. A second priced interval contributes
    # an exact penalty and correction of 2 at that optimum.
    problem = {
        "nodes": {"costs": [[0, 4], [0, 5], [0]], "usages": [[2, 0], [2, 0], [0]],
                  "intervals": [[0, 2], [0, 2], [0, 1]]},
        "edges": {"nodes": [[0, 1]], "costs": [[3, 3, 3, 3]]},
        "usage_limit": 2,
    }
    start = {"cost": 12, "strategies": [1, 1, 0],
             "toulbar": {"seed": 1, "mode": "vac", "hard_rows": [0], "prices": [[1, 1 << 48]]}}
    bounds = []
    status = _toulbar.solve(problem, start, lambda: 30, lambda lb, *_: bounds.append(lb))
    assert status == "RELAXATION_SOLVED" and max(bounds) == 7, (status, bounds)
    print(_toulbar.__file__, status, bounds)
