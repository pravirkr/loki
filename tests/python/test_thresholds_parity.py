"""CPU vs CUDA parity of the threshold schemes (statistical, not bit-identical).

CPU and CUDA use different RNGs; expect agreement within sampling noise.
"""

from __future__ import annotations

import numpy as np
import pytest

from loki import libloki

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        "cuda" not in libloki.available_backends(),
        reason="CUDA backend not built",
    ),
]

BP = np.array(
    [4.0, 9.0, 1.0, 2.25575101, 3.98980204, 3.0, 2.80514208, 3.20839363],
    dtype=np.float32,
)
N_SEEDS = 3
MIN_PD = 0.2


def _scheme(backend: str, seed: int, score_mode: str):
    return libloki.thresholds.DynamicThresholdScheme(
        BP,
        ref_ducy=0.1,
        wtsp=1.2,
        min_pd=MIN_PD,
        score_mode=score_mode,
        seed=seed,
        backend=backend,
        nthreads=8,
    )


@pytest.mark.parametrize("score_mode", ["boxcar_glrt", "double_boxcar_glrt"])
def test_cpu_cuda_designs_agree(score_mode: str) -> None:
    """Each backend's schedule has the target Pd and, judged by one CPU
    engine on fresh samples, the same cost as the other's."""
    judge = _scheme("cpu", 991, score_mode)
    signal = judge.simulate_h1_scores(1 << 17, 992)
    cost: dict[str, list[float]] = {"cpu": [], "cuda": []}
    for backend in cost:
        for seed in range(N_SEEDS):
            sol = _scheme(backend, seed, score_mode).solve()
            thresholds = sol["thresholds"]
            pd = float(np.mean(np.all(signal > thresholds[:, None], axis=0)))
            assert pd == pytest.approx(sol["pd"], rel=0.05)
            assert pd >= 0.93 * MIN_PD
            last = judge.evaluate(thresholds, 1 << 15, 993)[-1]
            cost[backend].append(
                (float(last["complexity_cumul"]) + float(last["complexity"])) / pd
            )
    assert np.mean(cost["cuda"]) == pytest.approx(np.mean(cost["cpu"]), rel=0.1)
