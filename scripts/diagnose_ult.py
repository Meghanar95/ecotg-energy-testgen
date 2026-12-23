import json, subprocess, tempfile, pathlib, re, collections
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path.home() / "ecotg"; PY = str(ROOT / ".venv-pynguin/bin/python")
data = json.load(open(ROOT / "subjects/ult/datasets/ULT.jsonl"))
def run(r):
    mod = f"ult_{r['task_id']}"
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / f"{mod}.py").write_text(r["code"])
        (d / f"test_{mod}.py").write_text(f"from {mod} import *\n\n" + "\n\n".join(r["tests"]) + "\n")
        try:
            p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"test_{mod}.py"],
                               cwd=d, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return "timeout", ""
        out = p.stdout + p.stderr
        if re.search(r"\d+ passed", out): return "ok", ""
        m = re.search(r"No module named '([\w\.]+)'", out)
        if m: return "missing module", m.group(1).split(".")[0]
        for k in ["NameError", "SyntaxError", "ImportError", "AttributeError", "TypeError", "AssertionError", "fixture"]:
            if k in out: return k, ""
        return "other", out.strip().splitlines()[-1][:100] if out.strip() else ""
with ThreadPoolExecutor(max_workers=48) as ex:
    res = list(ex.map(run, data))
kinds = collections.Counter(k for k, _ in res)
mods = collections.Counter(m for k, m in res if k == "missing module")
other = collections.Counter(m for k, m in res if k == "other")
print("categories:", dict(kinds))
print("\nmost common missing modules:", mods.most_common(25))
print("\nmissing-module functions recoverable by top 25:", sum(c for _, c in mods.most_common(25)))
print("\nsample 'other':", other.most_common(5))
