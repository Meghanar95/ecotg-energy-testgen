"""Select ULT subjects (v2): usable-function filter, complexity strata, disjoint pilot / S1 / router splits.

Usable = (1) no undefined names (pyflakes; ~21% of ULT modules use e.g. math/re/os without importing them),
         (2) the module imports under Python 3.10 (Pynguin's version), and
         (3) the target function exists and is callable.
Splits are drawn with a fixed seed (42): S1 = 75 per complexity quartile, then pilot 10 and router 500
from the remaining usable functions. Reference tests are stored apart and never shown to generators.
Run with:  ~/ecotg/.venv-eval310/bin/python scripts/select_subjects.py
"""
import csv, json, pathlib, random, subprocess, tempfile, collections, warnings
from concurrent.futures import ThreadPoolExecutor
from pyflakes import api as flakes_api, messages as flakes_msg

warnings.filterwarnings("ignore")
ROOT = pathlib.Path.home() / "ecotg"
PY = str(ROOT / ".venv-pynguin/bin/python")          # Python 3.10, same as Pynguin
OUT = ROOT / "subjects/ult_split"
SEED, PER_BAND, N_PILOT, N_ROUTER = 42, 75, 10, 500


class _Rep:
    def __init__(self): self.msgs = []
    def flake(self, m): self.msgs.append(m)
    def unexpectedError(self, *a): self.msgs.append("error")
    def syntaxError(self, *a): self.msgs.append("syntax")


def undefined_names(code):
    rep = _Rep()
    flakes_api.check(code, "m.py", rep)
    if "syntax" in rep.msgs:
        return ["<syntax>"]
    return sorted({m.message_args[0] for m in rep.msgs if isinstance(m, flakes_msg.UndefinedName)})


def check(r):
    und = undefined_names(r["code"])
    if und:
        return r, "undefined name"
    mod = f"ult_{r['task_id']}"
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / f"{mod}.py").write_text(r["code"])
        code = f"import {mod} as m, sys; sys.exit(0 if callable(getattr(m, {r['func_name']!r}, None)) else 3)"
        try:
            p = subprocess.run([PY, "-c", code], cwd=d, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return r, "import timeout"
    if p.returncode == 0:
        return r, "ok"
    if p.returncode == 3:
        return r, "function not found"
    return r, (p.stderr.strip().splitlines() or ["?"])[-1].split(":")[0]


def main():
    data = json.load(open(ROOT / "subjects/ult/datasets/ULT.jsonl"))
    with ThreadPoolExecutor(max_workers=48) as ex:
        results = list(ex.map(check, data))
    status = collections.Counter(s for _, s in results)
    ok = [r for r, s in results if s == "ok"]
    print("checked:", len(data), "| status:", dict(status))

    cc = sorted(int(r["cyclomatic_complexity"]) for r in ok)
    edges = [cc[len(cc) * i // 4] for i in (1, 2, 3)]
    band = lambda c: sum(c >= x for x in edges)
    bands = collections.defaultdict(list)
    for r in sorted(ok, key=lambda r: int(r["task_id"])):          # stable order before shuffling
        bands[band(int(r["cyclomatic_complexity"]))].append(r)
    rng = random.Random(SEED)
    s1, rest = [], []
    for b in range(4):
        items = bands[b][:]
        rng.shuffle(items)
        s1 += items[:PER_BAND]
        rest += items[PER_BAND:]
    rng.shuffle(rest)
    splits = {"s1": s1, "pilot": rest[:N_PILOT], "router": rest[N_PILOT:N_PILOT + N_ROUTER]}
    print("complexity band edges (>=):", edges, "| usable per band:", {b: len(v) for b, v in sorted(bands.items())})

    rows = []
    for name, items in splits.items():
        (OUT / name).mkdir(parents=True, exist_ok=True)
        (OUT / "ref_tests" / name).mkdir(parents=True, exist_ok=True)
        for r in items:
            mod = f"ult_{r['task_id']}"
            (OUT / name / f"{mod}.py").write_text(r["code"])
            (OUT / "ref_tests" / name / f"test_{mod}.py").write_text(
                f"from {mod} import *\n\n" + "\n\n".join(r["tests"]) + "\n")
            rows.append(dict(split=name, task_id=r["task_id"], module=mod, func_name=r["func_name"],
                             cc=r["cyclomatic_complexity"], band=band(int(r["cyclomatic_complexity"]))))
        mean = sum(int(r["cyclomatic_complexity"]) for r in items) / max(len(items), 1)
        print(f"{name:7s}: {len(items)} functions, cc mean {mean:.1f}")
    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "selection_status.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "func_name", "cc", "status"])
        for r, s in results:
            w.writerow([r["task_id"], r["func_name"], r["cyclomatic_complexity"], s])
    print("manifest:", OUT / "manifest.csv", "|", len(rows), "rows; per-function status in selection_status.csv")


if __name__ == "__main__":
    main()
