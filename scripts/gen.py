"""Generation harness (v6): run ONE generator over ONE split and measure GPU+CPU energy per function.

  --gen pynguin   G1  Pynguin, --budget seconds
  --gen llm       G2-G4  plain LLM with repair loop
  --gen hybrid    G5  CodaMosa-style: Pynguin, then LLM rounds on uncovered lines while coverage improves
  --gen coverup   G6  CoverUp-style: LLM suite, then LLM rounds on uncovered lines/branches while coverage improves
  --gen mutgen    G7  MuTGen-style: LLM suite, then LLM rounds on surviving (sampled) mutants while kills improve
e.g.  python scripts/gen.py --split pilot --gen coverup --model qwen-coder-32b-awq --rep 0

Writes runs/<split>/<label>/rep<k>/<module>/{<module>.py, test_<module>.py, done.json}
and appends one record per function to logs/gen.jsonl. Re-running skips finished functions.
"""
import argparse, ast, csv, json, os, pathlib, re, shutil, subprocess, sys, time
import xml.etree.ElementTree as ET

sys.path.insert(0, str(pathlib.Path(__file__).parent))
ROOT = pathlib.Path.home() / "ecotg"
SUBJ = ROOT / "subjects" / "ult_split"
MAX_LEN, MAX_NEW = 4096, 1536

# ----------------------------------------------------------------------------- helpers
def top_names(src):
    """Names of top-level functions and classes defined in the module under test."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    return {n.name for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def _span(node):
    start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
    return start, node.end_lineno


def header(mod):
    """Make every module-level name (including private helpers and its own imports) visible to tests."""
    return (f"import {mod} as _sut\n"
            f"globals().update({{k: v for k, v in vars(_sut).items() if not k.startswith('__')}})\n"
            f"from {mod} import *  # noqa\n")


def sanitize(code, mod, names):
    """Remove copies of the module's own functions/classes and prepend the import header."""
    dropped = 0
    try:
        tree = ast.parse(code)
        lines = code.splitlines()
        for n in reversed(tree.body):
            if (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and n.name in names and not n.name.startswith("test")):
                a, b = _span(n)
                del lines[a:b]
                dropped += 1
        code = "\n".join(lines)
    except SyntaxError:
        pass
    return header(mod) + "\n" + code + "\n", dropped


def _trim_to_parse(code):
    """Drop trailing lines (an answer cut off by the token limit) until the code parses."""
    lines = code.rstrip().splitlines()
    while lines:
        try:
            ast.parse("\n".join(lines))
            return "\n".join(lines)
        except SyntaxError:
            lines.pop()
    return ""


def extract(text):
    """Return the test code from a model answer, or None if it contains no usable test code.
    Accepts a final code block that was cut off by the token limit (no closing fence)."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    tail = re.search(r"```(?:python|py)?[ \t]*\n((?:(?!```).)*)$", text, re.S)   # unclosed last block
    if tail and tail.group(1).strip():
        blocks.append(_trim_to_parse(tail.group(1)))
    if not blocks:
        blocks = [_trim_to_parse(text)]
    blocks = [b for b in blocks if re.search(r"^\s*(async\s+)?def test", b, re.M)]
    return max(blocks, key=len) if blocks else None


def run_tests(work, testfile, py=None, timeout=120):
    """Run pytest, return pass/fail counts and the names of failing tests (from JUnit XML)."""
    py = py or str(ROOT / ".venv-pynguin" / "bin" / "python")   # Python 3.10 for every generator
    junit = work / "junit.xml"
    junit.unlink(missing_ok=True)
    try:
        p = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            f"--junitxml={junit.name}", testfile],
                           cwd=work, capture_output=True, text=True, timeout=timeout)
        log = (p.stdout + p.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        return dict(status="timeout", passed=0, failed=0, failing=[], log="pytest timed out")
    passed = failed = 0
    failing = []
    if junit.exists():
        try:
            for tc in ET.parse(junit).getroot().iter("testcase"):
                if tc.find("failure") is not None or tc.find("error") is not None:
                    failed += 1
                    failing.append((tc.get("classname", ""), tc.get("name", "")))
                else:
                    sk = tc.find("skipped")
                    if sk is None or "xfail" in (sk.get("type", "") + sk.get("message", "")).lower():
                        passed += 1       # xfail(strict=True) = expected-exception test, counts as passing
        except ET.ParseError:
            pass
    status = "ok" if passed and not failed else ("partial" if passed else "none_pass")
    return dict(status=status, passed=passed, failed=failed, failing=failing, log=log)


def drop_failing(code, failing):
    """Delete failing test functions (top level or inside test classes)."""
    names = {n.split("[")[0] for _, n in failing}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    lines = code.splitlines()
    spans = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names:
            spans.append(_span(n))
        elif isinstance(n, ast.ClassDef):
            methods = [m for m in n.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                       and m.name.startswith("test")]
            bad = [m for m in methods if m.name in names]
            if methods and len(bad) == len(methods):
                spans.append(_span(n))          # whole class failed
            else:
                spans += [_span(m) for m in bad]
    for a, b in sorted(spans, reverse=True):
        del lines[a:b]
    return "\n".join(lines) + "\n"


def prompt_for(mod, func, src):
    return (f"The Python module `{mod}` is shown below. Write a pytest test module for its function "
            f"`{func}`.\nRules:\n"
            f"- Import what you need from the module (for example `from {mod} import {func}`); "
            f"never copy or redefine code from it.\n"
            f"- Cover every branch of `{func}`, including error cases, with concrete assertions "
            f"on return values.\n"
            f"- Write many small test functions, each checking one behaviour, so that one wrong "
            f"expectation does not hide the others.\n"
            f"- Do not repeat the module's code in your answer.\n"
            f"- Return the whole test file in a single ```python code block and nothing else.\n\n"
            f"```python\n{src}\n```")


SYSTEM = "You are an expert Python developer who writes thorough, correct pytest unit tests."

# ----------------------------------------------------------------------------- coverage / mutants
import copy, random, tempfile, zlib
from concurrent.futures import ThreadPoolExecutor

PY310 = str(ROOT / ".venv-pynguin" / "bin" / "python")


def test_files(work, mod):
    return sorted(p.name for p in work.glob(f"test_{mod}*.py"))


def cov_info(work, mod, files):
    """Line/branch coverage of the module by the given test files (missing lines and branches)."""
    if not files:
        return None
    j = work / "cov_tmp.json"
    j.unlink(missing_ok=True)
    try:
        subprocess.run([PY310, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--cov={mod}",
                        "--cov-branch", f"--cov-report=json:{j.name}", *files],
                       cwd=work, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return None
    if not j.exists():
        return None
    data = json.loads(j.read_text())
    f = next(iter(data["files"].values()), None)
    if f is None:
        return None
    return dict(covered=f["summary"]["covered_lines"] + f["summary"].get("covered_branches", 0),
                missing_lines=f.get("missing_lines", []), missing_branches=f.get("missing_branches", []),
                executed_lines=f.get("executed_lines", []))


def func_range(src, func):
    try:
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func:
                return n.lineno, n.end_lineno
    except SyntaxError:
        pass
    return 1, 10 ** 9


SWAP_CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq,
            ast.NotEq: ast.Eq, ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In}
SWAP_BIN = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}


def sample_mutants(src, func, n=20, seed=0):
    """Small, fast internal mutant sample inside the target function (final scoring uses Cosmic Ray)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    lo, hi = func_range(src, func)
    pts = []
    for i, nd in enumerate(ast.walk(tree)):
        if not (lo <= getattr(nd, "lineno", 0) <= hi):
            continue
        if isinstance(nd, ast.Compare):
            pts += [(i, "cmp", j) for j, op in enumerate(nd.ops) if type(op) in SWAP_CMP]
        elif isinstance(nd, ast.BinOp) and type(nd.op) in SWAP_BIN:
            pts.append((i, "bin", 0))
        elif isinstance(nd, ast.BoolOp):
            pts.append((i, "bool", 0))
        elif isinstance(nd, ast.Constant) and isinstance(nd.value, bool):
            pts.append((i, "boolconst", 0))
        elif isinstance(nd, ast.Constant) and type(nd.value) in (int, float):
            pts.append((i, "const", 0))
    random.Random(seed).shuffle(pts)
    muts = []
    for i, kind, j in pts[:n]:
        t = copy.deepcopy(tree)
        nd = list(ast.walk(t))[i]
        orig = ast.get_source_segment(src, list(ast.walk(tree))[i]) or ast.unparse(nd)
        if kind == "cmp":
            nd.ops[j] = SWAP_CMP[type(nd.ops[j])]()
        elif kind == "bin":
            nd.op = SWAP_BIN[type(nd.op)]()
        elif kind == "bool":
            nd.op = ast.Or() if isinstance(nd.op, ast.And) else ast.And()
        elif kind == "boolconst":
            nd.value = not nd.value
        else:
            nd.value = nd.value + 1
        try:
            muts.append(dict(line=nd.lineno, orig=" ".join(orig.split())[:120],
                             mut=" ".join(ast.unparse(nd).split())[:120], src=ast.unparse(t)))
        except Exception:
            pass
    return muts


def surviving(work, mod, files, mutants):
    """Mutants not detected by the given test files (each run in a temporary copy)."""
    files = [f for f in files if count_tests(work, [f])]       # a file without tests detects nothing
    if not files:
        return list(mutants)

    def killed(m):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / f"{mod}.py").write_text(m["src"])
            for f in files:
                shutil.copy(work / f, d / f)
            try:
                p = subprocess.run([PY310, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *files],
                                   cwd=d, capture_output=True, text=True, timeout=30)
                return p.returncode not in (0, 5)       # 5 = no tests collected: nothing detected
            except subprocess.TimeoutExpired:
                return True
    with ThreadPoolExecutor(max_workers=8) as ex:
        kills = list(ex.map(killed, mutants))
    return [m for m, k in zip(mutants, kills) if not k]


def numbered(src):
    return "\n".join(f"{i:4d}| {line}" for i, line in enumerate(src.splitlines(), 1))


def ranges(nums):
    nums, out = sorted(set(nums)), []
    for x in nums:
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in out)


RULES = ("Rules:\n- Import what you need from the module; never copy or redefine code from it.\n"
         "- Use concrete assertions on return values.\n"
         "- Write many small test functions, each checking one behaviour.\n"
         "- Return only the NEW tests, as a complete test file, in a single ```python code block.\n\n")


def coverage_prompt(mod, func, src, lines, branches):
    br = ", ".join(f"{a}->{'exit' if b < 0 else b}" for a, b in branches)
    gap = f"these lines: {ranges(lines)}" if lines else ""
    if br:
        gap += (" and " if gap else "") + f"these branches: {br}"
    return (f"The Python module `{mod}` is shown below with line numbers. The existing tests for `{func}` "
            f"do not execute {gap}.\nWrite NEW pytest test functions that execute them.\n" + RULES +
            f"```python\n{numbered(src)}\n```")


def mutant_prompt(mod, func, src, survivors):
    lines = "\n".join(f"- line {m['line']}: `{m['orig']}` changed to `{m['mut']}`" for m in survivors[:10])
    return (f"The Python module `{mod}` is shown below with line numbers. The existing tests for `{func}` "
            f"still pass when the code is changed in these ways, so they would miss these bugs:\n{lines}\n"
            f"Write NEW pytest test functions that pass on the original code but fail on each changed "
            f"version.\n" + RULES + f"```python\n{numbered(src)}\n```")


# ----------------------------------------------------------------------------- generators
def llm_generate(ctx, work, mod, names, user_msg, outfile, repairs, st):
    """One LLM suite: generate, run, repair up to `repairs` times, keep the best round, drop failing tests."""
    llm, SP = ctx["llm"], ctx["SP"]
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg}]
    if ctx["n_tokens"](msgs) + 512 > MAX_LEN:
        st["prompt_too_long"] += 1
        return None
    tag, best, rounds = outfile.stem, None, 0
    while True:
        max_new = min(MAX_NEW, MAX_LEN - ctx["n_tokens"](msgs) - 16)
        if max_new < 256:
            break
        try:
            o = llm.chat(msgs, SP(temperature=0.0, max_tokens=max_new, repetition_penalty=1.05))[0].outputs[0]
        except Exception as exc:               # safety net: e.g. prompt longer than the context window
            st["prompt_too_long"] += 1
            (work / f"{tag}_round{rounds}_error.txt").write_text(repr(exc)[:2000])
            break
        st["tokens_out"] += len(o.token_ids)
        st["llm_calls"] += 1
        st["answers_hit_token_limit"] += getattr(o, "finish_reason", "") == "length"
        (work / f"{tag}_round{rounds}_answer.txt").write_text(
            f"# tokens: {len(o.token_ids)}  finish: {getattr(o, 'finish_reason', '?')}\n{o.text}")
        raw = extract(o.text)
        if raw is None:
            st["answers_without_code"] += 1
            feedback = ("Your answer did not contain the test file. Return the whole test file in one "
                        "```python code block and nothing else.")
        else:
            code, dropped = sanitize(raw, mod, names)
            st["redefined_sut"] += dropped
            outfile.write_text(code)
            res = run_tests(work, outfile.name)
            (work / f"{tag}_round{rounds}_pytest.txt").write_text(
                f"passed={res['passed']} failed={res['failed']} status={res['status']}\n{res['log']}")
            if best is None or res["passed"] > best[0]:
                best = (res["passed"], code, res)
            if res["status"] == "ok":
                break
            feedback = ("Running your test file gave these errors:\n```\n" + res["log"][-2000:] +
                        "\n```\nFix the failing tests (an expected value may be wrong). Keep the tests "
                        "that pass. Return the whole corrected test file in one ```python code block.")
        if rounds >= repairs:
            break
        rounds += 1
        st["repair_rounds"] += 1
        msgs = msgs[:2] + [{"role": "assistant", "content": o.text}, {"role": "user", "content": feedback}]
    if best is None or best[0] == 0:
        outfile.unlink(missing_ok=True)
        return best[2] if best else None
    code, res = best[1], best[2]
    if res["failing"]:
        code = drop_failing(code, res["failing"])
    outfile.write_text(code)
    return res


def run_pynguin(work, mod, budget):
    env = dict(os.environ, PYNGUIN_DANGER_AWARE="1")
    try:
        p = subprocess.run([str(ROOT / ".venv-pynguin" / "bin" / "pynguin"), "--project-path", ".",
                            "--module-name", mod, "--output-path", "pyn_out",
                            "--maximum_search_time", str(budget)],
                           cwd=work, env=env, capture_output=True, text=True, timeout=budget * 4 + 120)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    except OSError as exc:
        rc = f"error: {exc}"
    gen_file, testfile = work / "pyn_out" / f"test_{mod}.py", work / f"test_{mod}.py"
    if not gen_file.exists():
        return rc, None
    shutil.move(str(gen_file), testfile)
    res = run_tests(work, testfile.name)
    if res["passed"] == 0:
        testfile.unlink()
    elif res["failing"]:
        testfile.write_text(drop_failing(testfile.read_text(), res["failing"]))
    return rc, res


def feedback_rounds(ctx, kind, work, mod, func, src, names, n_rounds, st):
    """CoverUp / CodaMosa (kind='cov') or MuTGen (kind='mut') style improvement rounds."""
    lo, hi = func_range(src, func)
    mutants = sample_mutants(src, func, n=20, seed=zlib.crc32(mod.encode())) if kind == "mut" else []
    if kind == "mut":
        st["internal_mutants"] = len(mutants)
    for k in range(1, n_rounds + 1):
        files = test_files(work, mod)
        if kind == "cov":
            info = cov_info(work, mod, files)
            if info is None and not files:      # nothing yet (e.g. Pynguin produced no tests): whole function
                info = dict(covered=0, missing_lines=list(range(lo, min(hi, lo + 400) + 1)), missing_branches=[])
            if info is None:
                break
            lines = [x for x in info["missing_lines"] if lo <= x <= hi] or info["missing_lines"]
            branches = [b for b in info["missing_branches"] if lo <= b[0] <= hi] or info["missing_branches"]
            if not lines and not branches:
                break
            prompt, before = coverage_prompt(mod, func, src, lines, branches), info["covered"]
        else:
            if not mutants:
                break
            surv = surviving(work, mod, files, mutants)
            st.setdefault("internal_survivors_start", len(surv))
            if not surv:
                break
            prompt, before = mutant_prompt(mod, func, src, surv), len(surv)
        out = work / f"test_{mod}_r{k}.py"
        llm_generate(ctx, work, mod, names, prompt, out, 1, st)
        st["feedback_rounds"] += 1
        if not out.exists():
            break
        files = test_files(work, mod)
        if kind == "cov":
            after = (cov_info(work, mod, files) or {"covered": before})["covered"]
            improved = after > before
        else:
            after = len(surviving(work, mod, files, mutants))
            improved = after < before
            st["internal_survivors_end"] = after if improved else before
        if not improved:
            out.unlink()
            break
        st["feedback_files_kept"] += 1


# ----------------------------------------------------------------------------- EcoTG: residual rounds + features
def residual_prompt(mod, func, src, lines, branches, survivors):
    parts = []
    br = ", ".join(f"{a}->{'exit' if b < 0 else b}" for a, b in branches)
    gap = f"these lines: {ranges(lines)}" if lines else ""
    if br:
        gap += (" and " if gap else "") + f"these branches: {br}"
    if gap:
        parts.append(f"do not execute {gap}")
    if survivors:
        parts.append("still pass when the code is changed in these ways, so they would miss these bugs:\n" +
                     "\n".join(f"- line {m['line']}: `{m['orig']}` changed to `{m['mut']}`" for m in survivors[:10]))
    return (f"The Python module `{mod}` is shown below with line numbers. The existing tests for `{func}` " +
            "; and they ".join(parts) + "\nWrite NEW pytest test functions that execute the missing code and "
            "fail on each changed version while passing on the original code.\n" + RULES +
            f"```python\n{numbered(src)}\n```")


def static_features(src, func):
    """Cheap structural features of the target function (no execution)."""
    f = dict(f_lines=0, f_params=0, f_branches=0, f_loops=0, f_returns=0, f_raises=0, f_calls=0,
             f_depth=0, f_str_consts=0, f_annotated=0.0, f_regex=int("re." in src), f_module_lines=len(src.splitlines()))
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return f
    node = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name == func), None)
    if node is None:
        return f
    args = node.args.args + node.args.kwonlyargs
    f["f_lines"] = node.end_lineno - node.lineno + 1
    f["f_params"] = len(args)
    f["f_annotated"] = round(sum(a.annotation is not None for a in args) / max(len(args), 1), 2)

    def depth(n, d=0):
        kids = [depth(c, d + isinstance(c, (ast.If, ast.For, ast.While, ast.Try, ast.With)))
                for c in ast.iter_child_nodes(n)]
        return max([d] + kids)
    f["f_depth"] = depth(node)
    for n in ast.walk(node):
        f["f_branches"] += isinstance(n, (ast.If, ast.IfExp, ast.BoolOp, ast.Try, ast.ExceptHandler))
        f["f_loops"] += isinstance(n, (ast.For, ast.While, ast.comprehension))
        f["f_returns"] += isinstance(n, ast.Return)
        f["f_raises"] += isinstance(n, ast.Raise)
        f["f_calls"] += isinstance(n, ast.Call)
        f["f_str_consts"] += isinstance(n, ast.Constant) and isinstance(n.value, str)
    return f


def count_tests(work, files):
    return sum(len(re.findall(r"^\s*(?:async\s+)?def test", (work / x).read_text(), re.M)) for x in files)


def last_errors(work, mod, k):
    """pytest log of the last answer of round k, if its tests failed (used to avoid repeating the mistake)."""
    logs = sorted(work.glob(f"test_{mod}_e{k}_round*_pytest.txt"))
    if not logs:
        return ""
    t = logs[-1].read_text()
    return "" if "status=ok" in t.splitlines()[0] else t[-1500:]


def fresh_prompt(mod, func, src, errors):
    p = prompt_for(mod, func, src)
    if errors:
        p += ("\n\nAn earlier attempt at tests for this function failed with these errors; avoid the same "
              "mistakes (check expected values carefully against the code):\n```\n" + errors + "\n```")
    return p


def residual_round(ctx, work, mod, func, src, names, mutants, k, st, mode="residual", errors="", repairs=1):
    """One EcoTG round: measure residual state, ask the LLM for tests on what is left, keep the file if it helps.
    Returns the state before/after (used both for router training and for EcoTG's decisions)."""
    lo, hi = func_range(src, func)
    files = test_files(work, mod)
    info = cov_info(work, mod, files)
    if info is None:
        info = dict(covered=0, missing_lines=list(range(lo, min(hi, lo + 400) + 1)), missing_branches=[],
                    executed_lines=[])
    lines = [x for x in info["missing_lines"] if lo <= x <= hi]
    branches = [b for b in info["missing_branches"] if lo <= b[0] <= hi]
    executed = [x for x in info["executed_lines"] if lo <= x <= hi]
    surv = surviving(work, mod, files, mutants)
    state = dict(n_test_files=len(files), n_tests=count_tests(work, files),
                 func_line_cov=round(len(executed) / max(len(executed) + len(lines), 1), 3),
                 missing_lines=len(lines), missing_branches=len(branches),
                 n_mutants=len(mutants), survivors=len(surv),
                 surv_frac=round(len(surv) / max(len(mutants), 1), 3), covered_before=info["covered"])
    if not lines and not branches and not surv:
        return dict(state, kept=False, survivors_after=len(surv), covered_after=info["covered"], note="nothing left")
    out = work / f"test_{mod}_e{k}.py"
    tokens_before = st["tokens_out"]
    prompt = (residual_prompt(mod, func, src, lines, branches, surv) if mode == "residual"
              else fresh_prompt(mod, func, src, errors))
    state.update(mode=mode, prompt_hash=zlib.crc32(prompt.encode()))
    if prompt in st.setdefault("_prompts", set()):          # temperature 0: same prompt -> same answer
        return dict(state, kept=False, survivors_after=len(surv), covered_after=info["covered"], note="repeat skipped")
    st["_prompts"].add(prompt)
    llm_generate(ctx, work, mod, names, prompt, out, repairs, st)
    state["round_tokens"] = st["tokens_out"] - tokens_before
    if not out.exists():
        return dict(state, kept=False, survivors_after=len(surv), covered_after=info["covered"], note="no tests")
    files2 = test_files(work, mod)
    info2 = cov_info(work, mod, files2) or {"covered": info["covered"]}
    surv2 = surviving(work, mod, files2, mutants)
    kept = len(surv2) < len(surv) or info2["covered"] > info["covered"]
    if not kept:
        out.unlink()
        return dict(state, kept=False, survivors_after=len(surv), covered_after=info["covered"], note="no gain")
    return dict(state, kept=True, survivors_after=len(surv2), covered_after=info2["covered"], note="")


# ----------------------------------------------------------------------------- main
def main():
    from energy import EnergyMeter, idle_both

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--gen", choices=["llm", "pynguin", "hybrid", "coverup", "mutgen", "probe", "ecotg"], required=True)
    ap.add_argument("--model", default="qwen-coder-7b")
    ap.add_argument("--budget", type=int, default=60, help="Pynguin search seconds")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--repairs", type=int, default=2)
    ap.add_argument("--feedback", type=int, default=3, help="max improvement rounds (hybrid/coverup/mutgen)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--idle", type=float, default=30)
    ap.add_argument("--base", default="pynguin60", help="probe/ecotg: label of the Pynguin runs to start from")
    ap.add_argument("--rounds", type=int, default=3, help="ecotg: max residual rounds (each metered separately)")
    ap.add_argument("--base2", default="", help="ecotg v5: second base suite (Pynguin), added beside the LLM base suite")
    ap.add_argument("--subset", type=int, default=0, help="take N subjects, N/4 from each complexity band (manifest order)")
    ap.add_argument("--tag", default="", help="ecotg: label tag, e.g. 4 for EcoTG v4 (base = plain 32B suite)")
    args = ap.parse_args()

    label = {"llm": args.model, "pynguin": f"pynguin{args.budget}",
             "hybrid": f"hybrid-{args.model}-p{args.budget}",
             "probe": f"probe-{args.model}-from-{args.base}",
             "ecotg": f"ecotg{args.tag}-{args.model}-raw"}.get(args.gen, f"{args.gen}-{args.model}")
    if args.gen in ("coverup", "mutgen") and args.feedback != 3:   # controls with a different round cap (e.g. MF-1R)
        label += f"-f{args.feedback}"
    out = ROOT / "runs" / args.split / label / f"rep{args.rep}"
    out.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "logs" / "gen.jsonl"
    subjects = [r for r in csv.DictReader(open(SUBJ / "manifest.csv")) if r["split"] == args.split]
    if args.subset:
        per = args.subset // 4
        subjects = [s for b in range(4) for s in [x for x in subjects if int(x["band"]) == b][:per]]
    if args.limit:
        subjects = subjects[:args.limit]
    if args.gen in ("probe", "ecotg"):          # only functions whose Pynguin run exists
        base = ROOT / "runs" / args.split / args.base / f"rep{args.rep}"
        subjects = [s for s in subjects if (base / s["module"] / "done.json").exists()]
        base2 = ROOT / "runs" / args.split / args.base2 / f"rep{args.rep}" if args.base2 else None
        if base2:
            subjects = [s for s in subjects if (base2 / s["module"] / "done.json").exists()]
    todo = [s for s in subjects if not (out / s["module"] / "done.json").exists()]
    print(f"{label} rep{args.rep}: {len(subjects)} subjects, {len(todo)} to do", flush=True)
    if not todo:
        return

    ctx = None
    if args.gen != "pynguin":
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM, SamplingParams
        llm = LLM(model=str(ROOT / "models" / args.model), max_model_len=MAX_LEN,
                  gpu_memory_utilization=0.94, seed=42, max_num_seqs=4,
                  compilation_config={"cudagraph_capture_sizes": [1, 2, 4]})
        tok = llm.get_tokenizer()
        llm.chat([{"role": "user", "content": "hi"}], SamplingParams(max_tokens=8))  # warm-up
        def n_tokens(msgs):
            # count via the rendered text: in transformers 5, apply_chat_template(tokenize=True)
            # returns a dict, so len() of it is NOT the token count
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return len(tok(text, add_special_tokens=False)["input_ids"])
        ctx = dict(llm=llm, SP=SamplingParams, n_tokens=n_tokens)

    idle_g, idle_c = idle_both(args.idle)
    print(f"idle power: GPU {idle_g:.1f} W, CPU {idle_c:.1f} W", flush=True)

    for i, s in enumerate(todo, 1):
        mod, func = s["module"], s["func_name"]
        work = out / mod
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        src = (SUBJ / args.split / f"{mod}.py").read_text()
        (work / f"{mod}.py").write_text(src)
        names = top_names(src)
        st = {k: 0 for k in ("tokens_out", "llm_calls", "repair_rounds", "redefined_sut", "answers_without_code",
                             "answers_hit_token_limit", "prompt_too_long", "feedback_rounds",
                             "feedback_files_kept")}
        rec = dict(split=args.split, label=label, gen=args.gen, rep=args.rep, module=mod, func=func,
                   cc=int(s["cc"]), band=int(s["band"]))
        if args.gen == "ecotg":
            base_rec = json.loads((base / mod / "done.json").read_text())
            for f in (base / mod).glob(f"test_{mod}*.py"):
                shutil.copy(f, work / f.name)
            b2 = {}
            if base2:                                        # EcoTG v5: complementary Pynguin suite beside it
                b2 = json.loads((base2 / mod / "done.json").read_text())
                if (base2 / mod / f"test_{mod}.py").exists():
                    shutil.copy(base2 / mod / f"test_{mod}.py", work / f"test_{mod}_pyn.py")
            mutants = sample_mutants(src, func, n=20, seed=zlib.crc32(mod.encode()))
            rounds, mode, errors, fresh_tried = [], "residual", "", False
            for k in range(1, args.rounds + 1):
                tok0, calls0 = st["tokens_out"], st["llm_calls"]
                with EnergyMeter() as m:
                    r = residual_round(ctx, work, mod, func, src, names, mutants, k, st, mode=mode, errors=errors,
                                       repairs=1 if mode == "residual" else args.repairs)
                e = m.result()
                r.update(round=k, tokens=st["tokens_out"] - tok0, llm_calls=st["llm_calls"] - calls0,
                         seconds=e["seconds"], gpu_wh=e["gpu_wh"], cpu_wh=e["cpu_wh"],
                         net_wh=e["total_wh"] - (idle_g + idle_c) * e["seconds"] / 3600.0,
                         kill_gain=r["survivors"] - r["survivors_after"])
                rounds.append(r)
                print(f"    round {k} [{mode}]: survivors {r['survivors']}->{r['survivors_after']}, cov {r['covered_before']}"
                      f"->{r['covered_after']}, kept={r['kept']}, {e['seconds']:.1f}s, net {r['net_wh']:.3f} Wh", flush=True)
                if r.get("note") in ("nothing left", "repeat skipped") or st["prompt_too_long"]:
                    break
                # EcoTG v3: after a successful round keep targeting what is left; after a failed round never
                # resend the same prompt - switch once to a fresh-suite prompt with the errors; stop if that fails too
                if not r["kept"]:
                    if fresh_tried:
                        break
                    mode, errors, fresh_tried = "fresh", last_errors(work, mod, k), True
                else:
                    mode, errors = "residual", ""
            st.pop("_prompts", None)
            rec.update(static_features(src, func), **st, model=args.model, base=args.base, base2=args.base2,
                       ecotg_version=5 if base2 else 3,
                       base1_net_wh=base_rec.get("net_wh", 0.0), base2_net_wh=b2.get("net_wh", 0.0),
                       base_net_wh=base_rec.get("net_wh", 0.0) + b2.get("net_wh", 0.0),
                       base_seconds=base_rec.get("seconds", 0.0) + b2.get("seconds", 0.0),
                       rounds=rounds, idle_gpu_w=round(idle_g, 1), idle_cpu_w=round(idle_c, 1),
                       n_mutants=len(mutants))
            (work / "done.json").write_text(json.dumps(rec))
            with open(ROOT / "logs" / "ecotg.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{i}/{len(todo)}] {mod} cc={rec['cc']}: {len(rounds)} rounds, kept "
                  f"{sum(r['kept'] for r in rounds)}, LLM net {sum(r['net_wh'] for r in rounds):.3f} Wh "
                  f"(+ base {args.base} {rec['base_net_wh']:.3f} Wh)", flush=True)
            continue
        if args.gen == "probe":
            for f in (base / mod).glob(f"test_{mod}*.py"):
                shutil.copy(f, work / f.name)
            mutants = sample_mutants(src, func, n=20, seed=zlib.crc32(mod.encode()))
            with EnergyMeter() as m:
                r = residual_round(ctx, work, mod, func, src, names, mutants, 1, st)
            e = m.result()
            rec.update(static_features(src, func), **r, **st, **e, model=args.model,
                       idle_gpu_w=round(idle_g, 1), idle_cpu_w=round(idle_c, 1),
                       net_wh=e["total_wh"] - (idle_g + idle_c) * e["seconds"] / 3600.0)
            rec["kill_gain"] = r["survivors"] - r["survivors_after"]
            (work / "done.json").write_text(json.dumps(rec))
            with open(ROOT / "logs" / "probe.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{i}/{len(todo)}] {mod} cc={rec['cc']}: survivors {r['survivors']}->{r['survivors_after']}, "
                  f"cov {r['covered_before']}->{r['covered_after']}, kept={r['kept']}, "
                  f"{e['seconds']:.1f}s, net {rec['net_wh']:.3f} Wh", flush=True)
            continue
        with EnergyMeter() as m:
            if args.gen in ("pynguin", "hybrid"):
                rc, res = run_pynguin(work, mod, args.budget)
                rec["pynguin_rc"] = rc
            else:
                res = llm_generate(ctx, work, mod, names, prompt_for(mod, func, src),
                                   work / f"test_{mod}.py", args.repairs, st)
            if args.gen in ("hybrid", "coverup"):
                feedback_rounds(ctx, "cov", work, mod, func, src, names, args.feedback, st)
            elif args.gen == "mutgen":
                feedback_rounds(ctx, "mut", work, mod, func, src, names, args.feedback, st)
        e = m.result()
        if args.gen != "pynguin":
            rec.update(st)
        rec.update(status=res["status"] if res else "no_output",
                   passed_before_drop=res["passed"] if res else 0,
                   failed_dropped=res["failed"] if res else 0,
                   test_files=len(test_files(work, mod)),
                   idle_gpu_w=round(idle_g, 1), idle_cpu_w=round(idle_c, 1), **e,
                   net_wh=e["total_wh"] - (idle_g + idle_c) * e["seconds"] / 3600.0)
        (work / "done.json").write_text(json.dumps(rec))
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        extra = (f", feedback {st['feedback_files_kept']}/{st['feedback_rounds']} kept"
                 if args.gen in ("hybrid", "coverup", "mutgen") else "")
        print(f"[{i}/{len(todo)}] {mod} cc={rec['cc']}: {rec['status']}, kept "
              f"{rec['passed_before_drop']} dropped {rec['failed_dropped']}{extra}, "
              f"{e['seconds']:.1f}s, net {rec['net_wh']:.3f} Wh", flush=True)


if __name__ == "__main__":
    main()
