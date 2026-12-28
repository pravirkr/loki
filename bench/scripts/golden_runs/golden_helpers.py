"""Inputs and records of the golden runs that the loki CLI cannot make.

Usage (called by run_golden.sh):
    golden_helpers.py red <in.tim> <out.tim>      add seeded red noise
    golden_helpers.py tie <outdir> <backend>      run the exact-tie EP search
    golden_helpers.py envkey <loki-binary> <out>  record the environment key
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys

import numpy as np

HEADER_END = b"HEADER_END"


def red(source: str, target: str) -> None:
    """Add a random walk (power law of index 2) to a 32-bit .tim series."""
    raw = pathlib.Path(source).read_bytes()
    start = raw.index(HEADER_END) + len(HEADER_END)
    white = np.frombuffer(raw[start:], np.float32).astype(np.float64)
    rng = np.random.Generator(np.random.PCG64(11))
    walk = np.cumsum(rng.standard_normal(white.size)) * 0.003
    out = (white + walk - walk.mean()).astype(np.float32)
    pathlib.Path(target).write_bytes(raw[:start] + out.tobytes())


def tie(outdir: str, backend: str) -> None:
    """Taylor snap search whose leaves tie exactly at the trimming cutoff.

    Only the middle quarter of the series has weight. A segment without
    weight adds exactly nothing to a leaf, so every descendant of a leaf keeps
    its score and the bright source overflows the tree with groups of
    hundreds of equal scores: any cutoff falls inside a group.
    """
    from loki import libloki  # noqa: PLC0415

    nsamps, tsamp, nsegments = 2**18, 64e-6, 64
    rng = np.random.Generator(np.random.PCG64(5))
    phase = ((np.arange(nsamps) - nsamps / 2) * tsamp * 141.0) % 1
    ts_e = (rng.standard_normal(nsamps) + np.where(phase < 0.1, 20.0, 0.0)).astype(
        np.float32
    )
    ts_v = np.ones(nsamps, np.float32)
    for part in (slice(None, nsamps * 3 // 8), slice(nsamps * 5 // 8, None)):
        ts_e[part] = 0
        ts_v[part] = 0
    limits = [[-3000.0, 3000.0]] * 3 + [[140.0, 142.0]]
    cfg = libloki.configs.PulsarSearchConfig(
        nsamps=nsamps,
        tsamp=tsamp,
        nbins=32,
        eta=0.25,
        param_limits=np.array(limits),
        ducy_max=0.3,
        nthreads=1,
        max_process_memory_gb=4.0,
        nsegments=nsegments,
        prune_poly_order=len(limits),
        snr_min=6.0,
    )
    sweep = libloki.prune.EPFreqSweep(
        cfg,
        min_pd=0.1,
        show_progress=False,
        ref_segs=[nsegments // 2],
        backend=backend,
    )
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    sweep.execute(ts_e, ts_v, outdir, "tie")


def run(*cmd: str) -> str:
    try:
        return subprocess.run(  # noqa: S603
            cmd, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def cpu_model() -> str:
    info = pathlib.Path("/proc/cpuinfo")
    found = (
        re.search(r"^model name\s*:\s*(.*)$", info.read_text(), re.MULTILINE)
        if info.exists()
        else None
    )
    return found.group(1) if found else platform.processor()


def envkey(loki: str, target: str) -> None:
    """Record what bit-identity depends on (`key`) and what was run (`info`)."""
    from loki import libloki  # noqa: PLC0415

    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    query = "--query-gpu=name,driver_version"
    comment = run("readelf", "-p", ".comment", loki)
    record = {
        "key": {
            "machine": platform.machine(),
            "cpu": cpu_model(),
            "gpu": run("nvidia-smi", query, "--format=csv,noheader", "-i", device),
            "libc": " ".join(platform.libc_ver()),
            "compilers": sorted(set(re.findall(r"\]\s+(.*)", comment))),
            "threads": 1,
        },
        "info": {
            "loki_sha256": hashlib.sha256(pathlib.Path(loki).read_bytes()).hexdigest(),
            "module_commit": libloki.git_commit,
            "numpy": np.__version__,
        },
    }
    pathlib.Path(target).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    {"red": red, "tie": tie, "envkey": envkey}[sys.argv[1]](*sys.argv[2:])
