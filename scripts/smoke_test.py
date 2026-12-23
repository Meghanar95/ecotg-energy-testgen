"""Smoke test: one model writes pytest tests for one function; measure GPU energy and test quality."""
import sys, re, json, subprocess, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from energy import EnergyMeter, idle_both
from vllm import LLM, SamplingParams
import ast

def sanitize(code, target="classify_triangle", module="triangle"):
    """Remove any copy of the function under test and make sure it is imported."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, False
    lines = code.splitlines()
    redefined = False
    for node in reversed(tree.body):
        if isinstance(node, ast.FunctionDef) and node.name == target:
            del lines[node.lineno - 1 - len(node.decorator_list):node.end_lineno]
            redefined = True
    code = "\n".join(lines)
    if f"from {module} import" not in code:
        code = f"from {module} import {target}\n" + code
    return code, redefined

ROOT = pathlib.Path.home() / "ecotg"
name = sys.argv[1]
SRC = '''def classify_triangle(a, b, c):
    if a <= 0 or b <= 0 or c <= 0:
        raise ValueError("sides must be positive")
    if a + b <= c or a + c <= b or b + c <= a:
        return "invalid"
    if a == b == c:
        return "equilateral"
    if a == b or b == c or a == c:
        return "isosceles"
    return "scalene"
'''
PROMPT = ("Write a pytest test module for the function below. Import it with "
          "`from triangle import classify_triangle`. Cover every branch, including the ValueError. "
          "Return only one ```python code block.\n\n```python\n" + SRC + "```")

out = ROOT / "runs" / "smoke" / name
out.mkdir(parents=True, exist_ok=True)
(out / "triangle.py").write_text(SRC)

idle_g, idle_c = idle_both(10); idle_w = idle_g + idle_c                                   # GPU idle power before loading
llm = LLM(model=str(ROOT / "models" / name), max_model_len=4096,
          gpu_memory_utilization=0.94, seed=42, max_num_seqs=4, compilation_config={'cudagraph_capture_sizes': [1, 2, 4]})
llm.chat([{"role": "user", "content": "hi"}], SamplingParams(max_tokens=8))  # warm-up, not measured
sp = SamplingParams(temperature=0.0, max_tokens=1024)
with EnergyMeter() as m:                                     # measured: generation only
    res = llm.chat([{"role": "system", "content": "You are an expert Python tester."},
                    {"role": "user", "content": PROMPT}], sp)
text = res[0].outputs[0].text
tokens = len(res[0].outputs[0].token_ids)
blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
code, redefined = sanitize(blocks[0] if blocks else text)
(out / "test_triangle.py").write_text(code)

r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "--cov=triangle", "--cov-branch", "--cov-report=term", "test_triangle.py"],
                   cwd=out, capture_output=True, text=True)
cov = re.search(r"^TOTAL.*?(\d+)%\s*$", r.stdout, re.M)
summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
rec = dict(model=name, tokens=tokens, idle_gpu_w=round(idle_g, 1), idle_cpu_w=round(idle_c, 1), **m.result(),
           net_wh=m.result()["total_wh"] - idle_w * m.gpu.seconds / 3600.0,
           pytest=summary, redefined_sut=redefined, branch_cov=int(cov.group(1)) if cov else None)
print("RESULT " + json.dumps(rec))
with open(ROOT / "logs" / "smoke.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
