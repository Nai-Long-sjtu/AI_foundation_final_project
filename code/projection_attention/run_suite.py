"""Run the four single-head depth variants sequentially on GPU batched training."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from train import ROOT


CONFIGS = ((1, 0), (1, 1), (2, 0), (2, 1))


def summary_row(name, folder):
    path = folder / "summary.json"
    if not path.exists():
        return {"run": name, "status": "missing summary"}
    data = json.loads(path.read_text(encoding="utf-8"))
    test = data.get("test", {})
    stage2 = data.get("stage2", {})
    return {
        "run": name,
        "best_epoch": stage2.get("best_epoch"),
        "best_loss": stage2.get("best", {}).get("loss"),
        "test_loss": test.get("loss"),
        "proportion_mae_pp": test.get("proportion_mae_pp"),
        "expression_rmse": test.get("expression_rmse"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="newdata",
                        help="Output folder name under local_runs (default: newdata).")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", nargs="*", default=None,
                        help="Optional subset like --only 1,0 2,0")
    args = parser.parse_args()

    if args.only:
        wanted = set()
        for item in args.only:
            enc, bulk = item.split(",")
            wanted.add((int(enc), int(bulk)))
        configs = [item for item in CONFIGS if item in wanted]
    else:
        configs = list(CONFIGS)

    base = ROOT / "local_runs" / args.tag
    logs = base / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.time()
    for encoder_layers, bulk_layers in configs:
        name = f"compact_enc{encoder_layers}_bulk{bulk_layers}_gpu_batched"
        folder = base / name
        if (folder / "status.json").exists():
            status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
            if status.get("state") == "complete" and (folder / "summary.json").exists():
                print(f"[skip] {name} already complete", flush=True)
                rows.append(summary_row(name, folder))
                continue
        command = [
            sys.executable, str(ROOT / "run_local.py"),
            "--device", args.device, "--batched",
            "--batch-size", str(args.batch_size),
            "--encoder-layers", str(encoder_layers),
            "--bulk-layers", str(bulk_layers),
            "--threads", str(args.threads),
            "--output", str(folder),
        ]
        print(f"[run]  {name}", flush=True)
        print("       " + " ".join(command), flush=True)
        if args.dry_run:
            continue
        log_path = logs / f"enc{encoder_layers}_bulk{bulk_layers}.log"
        began = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            print(f"[fail] {name}; see {log_path}", flush=True)
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            print("\n".join(tail), flush=True)
            raise SystemExit(result.returncode)
        print(f"[done] {name} in {(time.time() - began) / 60:.1f} min", flush=True)
        rows.append(summary_row(name, folder))

    if args.dry_run:
        return
    print("\n=== suite summary ===", flush=True)
    header = f"{'run':36s} {'best_ep':>7s} {'best_loss':>10s} {'test_loss':>10s} {'prop_mae':>9s} {'expr_rmse':>9s}"
    print(header)
    for row in rows:
        print(
            f"{row.get('run', ''):36s} {str(row.get('best_epoch', '')):>7s} "
            f"{row.get('best_loss', 0):>10.6f} {row.get('test_loss', 0):>10.6f} "
            f"{row.get('proportion_mae_pp', 0):>9.4f} {row.get('expression_rmse', 0):>9.4f}"
        )
    print(f"\ntotal wall time: {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
