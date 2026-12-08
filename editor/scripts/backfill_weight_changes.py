import json
from pathlib import Path

from weditor.pilot import TASKS_PATH
from weditor.runner import weight_change_counts
from weditor.tasks import load_net, load_tasks
from weditor.tools import Env

ROOT = Path(__file__).resolve().parent.parent


def main():
    tasks = {t.id: t for t in load_tasks(TASKS_PATH)}
    for path in sorted((ROOT / "results" / "pilot_runs").glob("*.jsonl")):
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        changed = 0
        for row in rows:
            if "weights_changed" in row or not row.get("env_log") or row.get("task_id") not in tasks:
                continue
            task = tasks[row["task_id"]]
            start = load_net(task.start_net_file)
            env = Env(task, start)
            for call in row.get("env_log", []):
                env.call(call.get("name"), call.get("args", {}))
            row.update(weight_change_counts(start, env.net))
            changed += 1
        if changed:
            with path.open("w") as f:
                for row in rows:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
        print(path.name, "backfilled", changed)


if __name__ == "__main__":
    main()
