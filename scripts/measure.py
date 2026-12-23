"""Run any command and measure its GPU + CPU energy, minus idle power.
Usage: python scripts/measure.py --label NAME [--cwd DIR] -- command args..."""
import sys, json, argparse, subprocess, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from energy import EnergyMeter, idle_both
ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True); ap.add_argument("--cwd", default=".")
ap.add_argument("--idle", type=float, default=15)
args, cmd = ap.parse_known_args()
cmd = cmd[1:] if cmd and cmd[0] == "--" else cmd
idle_g, idle_c = idle_both(args.idle)
with EnergyMeter() as m:
    r = subprocess.run(cmd, cwd=args.cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
res = m.result()
rec = dict(label=args.label, returncode=r.returncode, idle_gpu_w=round(idle_g, 1),
           idle_cpu_w=round(idle_c, 1), **res,
           net_wh=res["total_wh"] - (idle_g + idle_c) * res["seconds"] / 3600.0)
print("RESULT " + json.dumps(rec))
with open(pathlib.Path.home() / "ecotg" / "logs" / "measure.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
