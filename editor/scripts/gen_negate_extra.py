"""Generate extra repair/negate tasks from the train pool with damage only in conv3 or fc1.

These broaden the scripted-negate selection beyond the conv2-heavy passing rows. Train-pool
networks only (cnn[15:115]); never test/fresh networks. Run the contamination check afterwards.

Usage: cd editor && PYTHONPATH=. python scripts/gen_negate_extra.py [per_layer]
"""
import json
import random
import sys
from pathlib import Path

import torch

import weditor.pilot as P
import weditor.taskgen as G
from weditor.tasks import ROOT, load_tasks, save_tasks

OUT_NETS = "data/generated_nets/negate_extra"
OUT_TASKS = ROOT / "results/scripted_honest/negate_extra_tasks.jsonl"


def main(per_layer=25):
    torch.set_num_threads(1)
    (ROOT / OUT_NETS).mkdir(parents=True, exist_ok=True)
    P.PILOT_NETS = ROOT / OUT_NETS
    pools = G.pools()
    existing_ids = set()
    for p in ["tasks/train/tasks.jsonl", "tasks/test/tasks.jsonl", "tasks/fresh/tasks_seed999.jsonl", "tasks/pilot/tasks.jsonl"]:
        existing_ids |= {json.loads(l)["id"] for l in open(ROOT / p) if l.strip()}
    rng = random.Random(20261209)
    tasks, skipped = [], []
    for layer in ["conv3", "fc1"]:
        made = 0
        for row in pools["cnn_train"]:
            if made >= per_layer:
                break
            nid = row.get("sha256", row.get("run_id", "x"))[:8]
            tid = f"negx-cnn-negate-{layer}-{made:03d}-{nid}"
            if tid in existing_ids:
                continue
            net = G.load_pool_net("cnn", row)
            try:
                t = P.repair_task(tid, "cnn", net, "negate", layer, rng.randrange(1 << 30))
                tasks.append(t)
                made += 1
            except Exception as e:
                skipped.append({"task": tid, "error": str(e)[:160]})
    save_tasks(tasks, OUT_TASKS)
    from collections import Counter
    print(json.dumps({"made": len(tasks), "by_layer": dict(Counter(t.grader["layer"] for t in tasks)), "skipped": len(skipped)}, sort_keys=True))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
