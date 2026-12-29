"""Compare two golden output trees (run_golden.sh) object by object, bit for bit.

Usage: python compare_h5.py <dirA> <dirB> [--expected-delta M.json] [--rtol R]
                            [--ignore-attr NAME ...]
       python compare_h5.py --self-test

Everything is compared unless it is named in SKIP_ATTRS or SKIP_DATASETS
(version, commit, command line and measured times). A tree without results, a
file or object on one side only, a different dtype or shape, or a different
environment key (environment_key.json: CPU, GPU, driver, compilers) fails.

Circular searches that overflow the world tree on CUDA (INVARIANT_FILES)
depend on the scheduling of the GPU. For them the top S/N must agree to
TOP_SNR_RTOL, the number of overloads to --overload-tol, and the number of
detections to --detection-band (relative, at least 10).

The flat table of a CUDA FFA search without candidates (ROW_ORDER_FILES) is
written in the order the GPU claims its slots: its rows are sorted before the
comparison, and duplicates are kept.

--expected-delta names the differences a change is meant to make:
    {"allow": [{"file": "cuda/epw_*", "path": "chunks/*", "kinds": ["value"]}]}
`file` and `path` are fnmatch patterns ("*" also matches "/"); an attribute's
path is "object@name". `kinds` (default: all) are missing, extra, dtype,
shape, value and invariant. The comparison passes if every difference matches
an entry. The environment key and an empty tree cannot be waived.

Exit 0 when the trees match.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import pathlib
import sys
import tempfile
from dataclasses import dataclass, field

import h5py
import numpy as np

SKIP_ATTRS = frozenset(
    {
        "loki_version",
        "producer_version",
        "ffa_version",
        "ep_sweep_version",
        "loki_commit",
        "command_line",
        "publish_command_line",
        "total_runtime",
        "peak_rss_gb",
        "timing_load_s",
        "timing_plan_s",
        "timing_postprocess_s",
        "timing_preprocess_s",
        "timing_publish_s",
        "timing_search_and_postprocess_s",
        "timing_search_s",
        "timing_total_s",
    }
)
SKIP_DATASETS = frozenset({"timer_stats"})
KEY_FILE = "environment_key.json"
INVARIANT_FILES = ("cuda/epo_*.h5",)
ROW_ORDER_FILES = ("cuda/ffa?_ffa_results.h5",)
TOP_SNR_RTOL = 1e-5
# Objects of an invariant file that do not depend on the overflow.
PLAN_OBJECTS = (
    "chunks/*/threshold_scheme",
    "chunks/*/branching_pattern",
    "chunks/*/param_limits",
    "chunks/*/scoring_widths",
)


@dataclass(frozen=True)
class Diff:
    file: str
    path: str
    kind: str
    detail: str = ""


@dataclass
class Options:
    rtol: float = 0.0
    ignore_attrs: frozenset[str] = frozenset()
    overload_tol: int = 5
    detection_band: float = 0.25
    allow: list[dict] = field(default_factory=list)


def classify(a, b, rtol: float) -> str | None:
    """Return the kind of difference between two values, or None."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype:
        # Fixed-length strings: the length is the value's, not the format's.
        return "value" if a.dtype.kind == b.dtype.kind == "S" else "dtype"
    if a.shape != b.shape:
        return "shape"
    if a.dtype.names:
        # Field by field: a compound's padding bytes are not data (the
        # writers copy them from uninitialised memory).
        kinds = [classify(a[n], b[n], rtol) for n in a.dtype.names]
        return next((k for k in kinds if k), None)
    if a.dtype.kind in "fc":
        if rtol > 0:
            same = np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True)
        else:
            same = a.tobytes() == b.tobytes()
    else:
        same = np.array_equal(a, b)
    return None if same else "value"


def describe(a, b) -> str:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"{a.dtype}{a.shape} != {b.dtype}{b.shape}"
    if a.size == 1:
        return f"{a.ravel()[0]!r:.100} != {b.ravel()[0]!r:.100}"
    if a.dtype.kind in "fiu":
        n = int(np.count_nonzero(a != b))
        d = np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))
        return f"{n} of {a.size} differ, max |d| = {d:.3g}"
    return f"shape {a.shape}"


def objects(handle: h5py.File) -> dict[str, h5py.HLObject]:
    found: dict[str, h5py.HLObject] = {"/": handle}
    handle.visititems(lambda name, obj: found.__setitem__(name, obj))
    return found


def compare_attrs(rel, path, oa, ob, opts) -> list[Diff]:
    diffs = []
    for name in sorted(set(oa.attrs) | set(ob.attrs)):
        if name in SKIP_ATTRS or name in opts.ignore_attrs:
            continue
        where = f"{path}@{name}"
        if name not in ob.attrs:
            diffs.append(Diff(rel, where, "missing"))
        elif name not in oa.attrs:
            diffs.append(Diff(rel, where, "extra"))
        else:
            a, b = oa.attrs[name], ob.attrs[name]
            kind = classify(a, b, opts.rtol)
            if kind:
                diffs.append(Diff(rel, where, kind, describe(a, b)))
    return diffs


def row_order(handle: h5py.File) -> tuple[frozenset[str], np.ndarray] | None:
    """Columns of the flat detection table and the order that sorts its rows."""
    if "snr" not in handle:
        return None
    n = handle["snr"].shape[0]
    columns = [
        k
        for k, v in sorted(handle.items())
        if isinstance(v, h5py.Dataset) and v.ndim > 0 and v.shape[0] == n
    ]
    rows = [np.ascontiguousarray(handle[k][()]).reshape(n, -1) for k in columns]
    keys = [r[:, j] for r in rows for j in range(r.shape[1])]
    return frozenset(columns), np.lexsort(keys)


def compare_exact(rel: str, fa: h5py.File, fb: h5py.File, opts) -> list[Diff]:
    diffs = []
    in_a, in_b = objects(fa), objects(fb)
    orders = None
    if any(fnmatch.fnmatch(rel, p) for p in ROW_ORDER_FILES):
        orders = row_order(fa), row_order(fb)
    diffs += [Diff(rel, n, "missing") for n in sorted(set(in_a) - set(in_b))]
    diffs += [Diff(rel, n, "extra") for n in sorted(set(in_b) - set(in_a))]
    for name in sorted(set(in_a) & set(in_b)):
        oa, ob = in_a[name], in_b[name]
        diffs += compare_attrs(rel, name, oa, ob, opts)
        if isinstance(oa, h5py.Dataset) != isinstance(ob, h5py.Dataset):
            diffs.append(Diff(rel, name, "dtype", "a dataset against a group"))
        elif isinstance(oa, h5py.Dataset):
            if name.rsplit("/", 1)[-1] in SKIP_DATASETS:
                if oa.dtype != ob.dtype:
                    diffs.append(Diff(rel, name, "dtype", describe(oa[()], ob[()])))
                continue
            a, b = oa[()], ob[()]
            if orders and all(o and name in o[0] for o in orders):
                a, b = a[orders[0][1]], b[orders[1][1]]
            kind = classify(a, b, opts.rtol)
            if kind:
                diffs.append(Diff(rel, name, kind, describe(a, b)))
    return diffs


def overload_summary(handle: h5py.File) -> tuple[float, int, int]:
    snr = handle["detections/snr"][()]
    top = float(snr.max()) if snr.size else 0.0
    return top, int(handle["run_stats"].attrs["n_overloads"]), int(snr.size)


def compare_invariant(rel: str, fa: h5py.File, fb: h5py.File, opts) -> list[Diff]:
    """Compare what does not depend on which leaves an overflow trims."""
    diffs = []
    in_a, in_b = objects(fa), objects(fb)
    diffs += [Diff(rel, n, "missing") for n in sorted(set(in_a) - set(in_b))]
    diffs += [Diff(rel, n, "extra") for n in sorted(set(in_b) - set(in_a))]
    for name in sorted(set(in_a) & set(in_b)):
        oa, ob = in_a[name], in_b[name]
        if not (isinstance(oa, h5py.Dataset) and isinstance(ob, h5py.Dataset)):
            continue
        if oa.dtype != ob.dtype or oa.ndim != ob.ndim:
            diffs.append(Diff(rel, name, "dtype", f"{oa.dtype} != {ob.dtype}"))
        elif any(fnmatch.fnmatch(name, p) for p in PLAN_OBJECTS):
            kind = classify(oa[()], ob[()], opts.rtol)
            if kind:
                diffs.append(Diff(rel, name, kind, describe(oa[()], ob[()])))
    if {"detections/snr", "run_stats"} - (set(in_a) & set(in_b)):
        return [*diffs, Diff(rel, "detections/snr", "invariant", "no detections")]
    (top_a, over_a, n_a), (top_b, over_b, n_b) = map(overload_summary, (fa, fb))
    print(
        f"  {rel}: top S/N {top_a:.6f} / {top_b:.6f}, overloads {over_a} / "
        f"{over_b}, detections {n_a} / {n_b}"
    )
    if min(over_a, over_b) == 0 or abs(over_a - over_b) > opts.overload_tol:
        diffs.append(
            Diff(rel, "run_stats@n_overloads", "invariant", f"{over_a} != {over_b}")
        )
    if abs(top_a - top_b) > TOP_SNR_RTOL * max(top_a, top_b):
        diffs.append(Diff(rel, "detections/snr", "invariant", f"{top_a} != {top_b}"))
    if abs(n_a - n_b) > max(10, opts.detection_band * max(n_a, n_b)):
        diffs.append(Diff(rel, "detections", "invariant", f"{n_a} != {n_b} rows"))
    return diffs


def compare_json(rel: str, a, b, path: str = "") -> list[Diff]:
    if isinstance(a, dict) and isinstance(b, dict):
        diffs = [Diff(rel, f"{path}/{k}", "missing") for k in a.keys() - b.keys()]
        diffs += [Diff(rel, f"{path}/{k}", "extra") for k in b.keys() - a.keys()]
        for k in sorted(a.keys() & b.keys()):
            diffs += compare_json(rel, a[k], b[k], f"{path}/{k}")
        return diffs
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [Diff(rel, path, "shape", f"{len(a)} != {len(b)} items")]
        return [
            d
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for d in compare_json(rel, x, y, f"{path}/{i}")
        ]
    if type(a) is not type(b):
        return [Diff(rel, path, "dtype", f"{a!r:.60} != {b!r:.60}")]
    return [] if a == b else [Diff(rel, path, "value", f"{a!r:.60} != {b!r:.60}")]


def results(tree: pathlib.Path) -> set[str]:
    return {
        f.relative_to(tree).as_posix()
        for suffix in ("*.h5", "*.json")
        for f in tree.rglob(suffix)
        if f.name != KEY_FILE
    }


def key_error(da: pathlib.Path, db: pathlib.Path) -> str | None:
    keys = []
    for tree in (da, db):
        path = tree / KEY_FILE
        if not path.is_file():
            return f"{tree}: no {KEY_FILE}"
        keys.append(json.loads(path.read_text())["key"])
    return None if keys[0] == keys[1] else f"environment key: {keys[0]} != {keys[1]}"


def compare_file(rel: str, pa: pathlib.Path, pb: pathlib.Path, opts) -> list[Diff]:
    if rel.endswith(".json"):
        return compare_json(rel, json.loads(pa.read_text()), json.loads(pb.read_text()))
    with h5py.File(pa) as fa, h5py.File(pb) as fb:
        if any(fnmatch.fnmatch(rel, p) for p in INVARIANT_FILES):
            return compare_invariant(rel, fa, fb, opts)
        return compare_exact(rel, fa, fb, opts)


def allowed_by(diff: Diff, allow: list[dict]) -> int | None:
    for i, entry in enumerate(allow):
        if (
            fnmatch.fnmatch(diff.file, entry["file"])
            and fnmatch.fnmatch(diff.path, entry.get("path", "*"))
            and diff.kind in entry.get("kinds", [diff.kind])
        ):
            return i
    return None


def compare_trees(da: pathlib.Path, db: pathlib.Path, opts: Options) -> bool:
    error = key_error(da, db)
    if error:
        print(error)
        return False
    in_a, in_b = results(da), results(db)
    if not in_a or not in_b:
        print("no result files to compare")
        return False
    ok = True
    used: set[int] = set()
    for rel in sorted(in_a | in_b):
        if rel not in in_b:
            diffs = [Diff(rel, "", "missing")]
        elif rel not in in_a:
            diffs = [Diff(rel, "", "extra")]
        else:
            diffs = compare_file(rel, da / rel, db / rel, opts)
        matched = [allowed_by(d, opts.allow) for d in diffs]
        used |= {m for m in matched if m is not None}
        unexpected = [d for d, m in zip(diffs, matched, strict=True) if m is None]
        verdict = "identical" if not diffs else "expected delta"
        if any(fnmatch.fnmatch(rel, p) for p in INVARIANT_FILES) and not diffs:
            verdict = "invariants hold"
        print(f"{rel}: {'DIFFERENT' if unexpected else verdict}")
        for d in unexpected[:20]:
            print(f"  {d.kind} {d.path} {d.detail}")
        ok &= not unexpected
    for i in sorted(set(range(len(opts.allow))) - used):
        print(f"note: expected delta not seen: {opts.allow[i]}")
    return ok


# --- Self-test: every kind of mutation must be caught -----------------------


def write_tree(tree: pathlib.Path) -> None:
    (tree / "cuda").mkdir(parents=True)
    (tree / KEY_FILE).write_text(json.dumps({"key": {"cpu": "x"}, "info": {}}))
    (tree / "cuda/refold.json").write_text(json.dumps({"targets": [{"snr": 9.5}]}))
    stats = np.zeros(2, dtype=[("level", "u4"), ("score", "f4")])
    for name in ("ep_a.h5", "epo_b.h5"):
        with h5py.File(tree / "cuda" / name, "w") as f:
            f.attrs["loki_version"] = "1"
            f.attrs["total_runtime"] = np.float32(1)
            f.attrs["snr_min"] = 7.0
            f.attrs["path_model"] = "taylor"
            f["detections/snr"] = np.linspace(8, 60, 100, dtype=np.float32)
            f["detections/width"] = np.arange(100, dtype=np.uint32)
            f["chunks/c0/threshold_scheme"] = np.arange(4, dtype=np.float32)
            f["chunks/c0/level_stats"] = stats
            f["chunks/c0/timer_stats"] = np.ones(3, np.float32)
            f.create_group("run_stats").attrs["n_overloads"] = 40

    with h5py.File(tree / "cuda/ffap_ffa_results.h5", "w") as f:
        f["snr"] = np.array([9, 8, 8, 7], np.float32)
        f["param_sets"] = np.array([[1, 5], [2, 6], [2, 6], [3, 7]], np.float64)


def self_test() -> bool:
    def edit(name, change):
        def apply(tree):
            with h5py.File(tree / "cuda" / name, "r+") as f:
                change(f)

        return apply

    def replace(path, convert):
        def change(f):
            value = convert(f[path][()])
            del f[path]
            f[path] = value

        return change

    def bump(path, index, value):
        def change(f):
            f[path][index] = value

        return change

    def level_score(f):
        table = f["chunks/c0/level_stats"][()]
        table["score"][1] = 1
        f["chunks/c0/level_stats"][()] = table

    ulp = np.nextafter(np.float32(60), np.float32(61))
    # name, change to tree B, expected verdict
    cases = [
        ("identical trees", lambda _t: None, True),
        (
            "version",
            edit("ep_a.h5", lambda f: f.attrs.modify("loki_version", "2")),
            True,
        ),
        ("runtime", edit("ep_a.h5", bump("chunks/c0/timer_stats", 0, 5)), True),
        ("one ulp", edit("ep_a.h5", bump("detections/snr", 99, ulp)), False),
        ("compound field", edit("ep_a.h5", level_score), False),
        (
            "missing dataset",
            edit("ep_a.h5", lambda f: f.pop("detections/width")),
            False,
        ),
        ("extra dataset", edit("ep_a.h5", lambda f: f.create_group("new")), False),
        (
            "changed attribute",
            edit("ep_a.h5", lambda f: f.attrs.modify("path_model", "chebyshev")),
            False,
        ),
        ("missing attribute", edit("ep_a.h5", lambda f: f.attrs.pop("snr_min")), False),
        (
            "dtype",
            edit("ep_a.h5", replace("detections/width", lambda x: x.astype("u2"))),
            False,
        ),
        (
            "shape",
            edit("ep_a.h5", replace("detections/snr", lambda x: x[:-1])),
            False,
        ),
        ("missing file", lambda t: (t / "cuda/ep_a.h5").unlink(), False),
        (
            "json value",
            lambda t: (t / "cuda/refold.json").write_text(
                '{"targets": [{"snr": 9.6}]}'
            ),
            False,
        ),
        (
            "no files",
            lambda t: [f.unlink() for f in (t / "cuda").iterdir()],
            False,
        ),
        (
            "environment key",
            lambda t: (t / KEY_FILE).write_text('{"key": {"cpu": "y"}}'),
            False,
        ),
        ("no environment key", lambda t: (t / KEY_FILE).unlink(), False),
        (
            "overflow: fewer rows",
            edit("epo_b.h5", replace("detections/snr", lambda x: x[10:])),
            True,
        ),
        (
            "overflow: rows outside the band",
            edit("epo_b.h5", replace("detections/snr", lambda x: x[60:])),
            False,
        ),
        (
            "overflow: top S/N",
            edit("epo_b.h5", bump("detections/snr", 99, 60.1)),
            False,
        ),
        (
            "overflow: count",
            edit(
                "epo_b.h5",
                lambda f: f["run_stats"].attrs.modify("n_overloads", 50),
            ),
            False,
        ),
        (
            "overflow: none",
            edit("epo_b.h5", lambda f: f["run_stats"].attrs.modify("n_overloads", 0)),
            False,
        ),
        (
            "overflow: thresholds",
            edit("epo_b.h5", bump("chunks/c0/threshold_scheme", 0, 9)),
            False,
        ),
    ]

    def reorder(f, rows):
        for name in ("snr", "param_sets"):
            f[name][()] = f[name][()][rows]

    flat = "ffap_ffa_results.h5"
    cases += [
        ("row order", edit(flat, lambda f: reorder(f, [2, 0, 3, 1])), True),
        (
            "row lost to a duplicate",
            edit(flat, lambda f: reorder(f, [0, 1, 1, 1])),
            False,
        ),
        ("row values mixed", edit(flat, lambda f: reorder(f, [0] * 4)), False),
    ]
    delta = [{"file": "cuda/ep_a*", "path": "detections/*", "kinds": ["value"]}]
    both = cases[3][1]
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        base = pathlib.Path(tmp)
        runs = [(*c, Options()) for c in cases]
        runs += [
            ("expected delta", both, True, Options(allow=delta)),
            ("delta of another kind", cases[5][1], False, Options(allow=delta)),
            ("delta elsewhere", cases[7][1], False, Options(allow=delta)),
            ("key not waivable", cases[14][1], False, Options(allow=[{"file": "*"}])),
            ("empty not waivable", cases[13][1], False, Options(allow=[{"file": "*"}])),
        ]
        for i, (name, change, expected, opts) in enumerate(runs):
            trees = [base / f"{i}{side}" for side in "ab"]
            for tree in trees:
                write_tree(tree)
            change(trees[1])
            passed = compare_trees(*trees, opts) == expected
            print(f"[{'ok' if passed else 'FAIL'}] {name}")
            ok &= passed
    print("self-test passed" if ok else "self-test FAILED")
    return ok


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("a", nargs="?", type=pathlib.Path)
    p.add_argument("b", nargs="?", type=pathlib.Path)
    p.add_argument("--rtol", type=float, default=0.0)
    p.add_argument("--ignore-attr", nargs="*", default=[])
    p.add_argument("--expected-delta", type=pathlib.Path)
    p.add_argument("--overload-tol", type=int, default=5)
    p.add_argument("--detection-band", type=float, default=0.25)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return 0 if self_test() else 1
    if args.a is None or args.b is None:
        p.error("two output trees are required")
    opts = Options(
        rtol=args.rtol,
        ignore_attrs=frozenset(args.ignore_attr),
        overload_tol=args.overload_tol,
        detection_band=args.detection_band,
    )
    if args.expected_delta:
        opts.allow = json.loads(args.expected_delta.read_text())["allow"]
    return 0 if compare_trees(args.a.resolve(), args.b.resolve(), opts) else 1


if __name__ == "__main__":
    sys.exit(main())
