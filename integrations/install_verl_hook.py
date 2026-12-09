"""Wire the numeric vLLM replica and the per-batch audit into pinned veRL."""

import argparse
import subprocess
from pathlib import Path

from opd_tfm.runtime import VERL_COMMIT

EDITS = {
    "verl/workers/rollout/vllm_rollout/vllm_async_server.py": (
        "        self.server_class = ray.remote(vLLMHttpServer)",
        """        from opd_tfm.verl_server import NumericServer

        self.server_class = ray.remote(NumericServer)""",
    ),
    "verl/trainer/ppo/v1/trainer_base.py": (
        "        metrics.update(old_log_prob_metrics)",
        """        metrics.update(old_log_prob_metrics)

        from opd_tfm.verl_diagnostics import audit_rollout_batch

        metrics.update(audit_rollout_batch(tq, batch, self.config, self.global_steps))""",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    command = ["git", "-C", str(args.checkout)]
    rev = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    if rev != VERL_COMMIT:
        parser.error(f"veRL must be checked out at {VERL_COMMIT}; got {rev}")
    pending = {}
    for relative, (before, after) in EDITS.items():
        path = args.checkout / relative
        original = subprocess.check_output([*command, "show", f"HEAD:{relative}"], text=True)
        if original.count(before) != 1:
            parser.error(f"Pinned source does not match the expected hook location in {relative}")
        patched = original.replace(before, after)
        current = path.read_text(encoding="utf-8")
        if current == patched:
            continue
        if args.check:
            parser.error(f"OPD hook missing or differs from the expected source in {relative}")
        if current != original:
            parser.error(f"Upstream file has local changes: {relative}")
        pending[path] = patched
    for path, patched in pending.items():
        path.write_text(patched, encoding="utf-8")


if __name__ == "__main__":
    main()
