"""Mutation score of one test file against one module, using Cosmic Ray in a temporary copy."""
import sys, subprocess, tempfile, shutil, pathlib, re
module, tests = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    shutil.copy(module, d / module.name)
    shutil.copy(tests, d / ("test_" + module.stem + ".py"))
    (d / "cr.toml").write_text(f'''[cosmic-ray]
module-path = "{module.name}"
timeout = 10.0
excluded-modules = []
test-command = "python -m pytest -x -q -p no:cacheprovider test_{module.stem}.py"
[cosmic-ray.distributor]
name = "local"
''')
    run = lambda *a: subprocess.run(a, cwd=d, capture_output=True, text=True)
    base = run("python", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"test_{module.stem}.py")
    label = tests.parent.name if tests.parent.name != "tests" else tests.parent.parent.name
    if base.returncode != 0:
        print(f"{label}: suite fails on the original code -> mutation score not defined"); sys.exit()
    run("cosmic-ray", "init", "cr.toml", "s.sqlite")
    run("cosmic-ray", "exec", "cr.toml", "s.sqlite")
    rate = run("cr-rate", "s.sqlite").stdout.strip()
    total = re.search(r"total jobs: (\d+)", run("cr-report", "s.sqlite").stdout)
    print(f"{label}: mutation score {100 - float(rate):.1f}%  (mutants: {total.group(1) if total else '?'})")
