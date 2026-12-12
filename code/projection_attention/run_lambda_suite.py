"""Run encoder=1/bulk=0 with expression weights 0.05 and 0.1 on GPU batched training."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from train import ROOT


WEIGHTS = (0.05, 0.10)


def summary_row(weight, folder):
    path = folder / "summary.json"
    if not path.exists():
        return {"lambda": weight, "run": folder.name, "status": "missing summary"}
    data = json.loads(path.read_text(encoding="utf-8"))
    test = data.get("test", {})
    stage2 = data.get("stage2", {})
    return {
        "lambda": weight,
        "run": folder.name,
        "best_epoch": stage2.get("best_epoch"),
        "best_loss": stage2.get("best", {}).get("loss"),
        "test_loss": test.get("loss"),
        "proportion_mae_pp": test.get("proportion_mae_pp"),
        "expression_rmse": test.get("expression_rmse"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="lambda",
                        help="Output folder name under local_runs (default: lambda).")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", nargs="*", type=float, default=None,
                        help="Optional subset of weights, e.g. --only 0.05")
    args = parser.parse_args()

    weights = list(WEIGHTS)
    if args.only:
        weights = [weight for weight in weights if weight in args.only]
    base = ROOT / "local_runs" / args.tag
    logs = base / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.time()
    for weight in weights:
        label = f"{weight:g}"
        name = f"compact_enc1_bulk0_lam{label}_gpu_batched"
        folder = base / name
        if (folder / "status.json").exists():
            status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
            if status.get("state") == "complete" and (folder / "summary.json").exists():
                print(f"[skip] {name} already complete", flush=True)
                rows.append(summary_row(weight, folder))
                continue
        command = [
            sys.executable, str(ROOT / "run_local.py"),
            "--device", args.device, "--batched",
            "--batch-size", str(args.batch_size),
            "--encoder-layers", "1", "--bulk-layers", "0",
            "--expression-weight", label,
            "--threads", str(args.threads),
            "--output", str(folder),
        ]
        print(f"[run]  {name}", flush=True)
        print("       " + " ".join(command), flush=True)
        if args.dry_run:
            continue
        log_path = logs / f"enc1_bulk0_lam{label}.log"
        began = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            print(f"[fail] {name}; see {log_path}", flush=True)
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            print("\n".join(tail), flush=True)
            raise SystemExit(result.returncode)
        print(f"[done] {name} in {(time.time() - began) / 60:.1f} min", flush=True)
        rows.append(summary_row(weight, folder))

    if args.dry_run:
        return
    print("\n=== lambda suite summary ===", flush=True)
    print(f"{'lambda':>7s} {'best_ep':>8s} {'best_loss':>11s} {'test_loss':>11s} {'prop_mae':>9s} {'expr_rmse':>10s}")
    for row in rows:
        print(
            f"{row.get('lambda', 0):>7g} {str(row.get('best_epoch', '')):>8s} "
            f"{row.get('best_loss', 0):>11.7f} {row.get('test_loss', 0):>11.7f} "
            f"{row.get('proportion_mae_pp', 0):>9.4f} {row.get('expression_rmse', 0):>10.4f}"
        )
    print("\nnote: test_loss depends on lambda, so compare proportion_mae_pp and expression_rmse across weights.",
          flush=True)
    print(f"total wall time: {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
