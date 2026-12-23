"""Select the EcoTG records of the main S1 run (v5, repetition 0) from logs/ecotg.jsonl.
python analysis/extract_ecotg.py logs/ecotg.jsonl > work/eco_s1.jsonl"""
import json, sys
seen = set()
for line in open(sys.argv[1]):
    if not line.strip():
        continue
    r = json.loads(line)
    if r["split"] == "s1" and r["label"] == "ecotg5-qwen-coder-32b-awq-raw" and r["rep"] == 0 and r["module"] not in seen:
        seen.add(r["module"])
        print(line.rstrip("\n"))
