"""Wire NumericServer into the vLLM replica in a pinned veRL source checkout."""

import argparse
import subprocess
from pathlib import Path

VERL_COMMIT = "769b3e600203af5257caad7b7cdb4588b75e4e2e"
SERVER = "verl/workers/rollout/vllm_rollout/vllm_async_server.py"
BEFORE = "        self.server_class = ray.remote(vLLMHttpServer)"
AFTER = """        from opd_tfm.verl_server import NumericServer

        self.server_class = ray.remote(NumericServer)"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rev = subprocess.check_output(["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True).strip()
    if rev != VERL_COMMIT:
        parser.error(f"veRL must be checked out at {VERL_COMMIT}; got {rev}")
    path = args.checkout / SERVER
    original = subprocess.check_output(["git", "-C", str(args.checkout), "show", f"HEAD:{SERVER}"], text=True)
    if original.count(BEFORE) != 1:
        parser.error("Pinned veRL vLLM replica no longer matches the integration")
    patched = original.replace(BEFORE, AFTER)
    current = path.read_text(encoding="utf-8")
    if current == patched:
        return
    if args.check:
        parser.error("The OPD vLLM replica hook is missing or differs from the expected source")
    if current != original:
        parser.error("The upstream server has local changes")
    path.write_text(patched, encoding="utf-8")


if __name__ == "__main__":
    main()
