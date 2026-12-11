"""Export a complete veRL checkpoint to local evaluation weights."""

import subprocess
import sys
from pathlib import Path

from .artifacts import file_hash, new_artifact, read_json, write_json
from .runtime import VERL_COMMIT, batches_per_round, check_verl


def export_checkpoint(run, step, verl, destination):
    run = Path(run)
    meta = read_json(run / "run.json")
    data = meta["export"]
    trainer_step = step * batches_per_round(data.get("schedule"))
    upstream = check_verl(verl)
    limit = int((run / "checkpoints/latest_checkpointed_iteration.txt").read_text().strip())
    if meta["verl_revision"] != VERL_COMMIT or not 1 <= trainer_step <= limit:
        raise ValueError("Checkpoint is outside the saved run or belongs to another veRL revision")
    source = (run / "checkpoints" / f"global_step_{trainer_step}").resolve(strict=True)
    if meta["method"] == "grpo":
        source = source / "actor"
    expected = read_json(source / "fsdp_config.json")["world_size"]
    if len(list(source.glob(f"model_world_size_{expected}_rank_*.pt"))) != expected:
        raise ValueError(f"Checkpoint {source} is missing model shards")
    with new_artifact(destination) as output:
        weights = output / "weights"
        subprocess.run(
            [sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
             "--local_dir", str(source), "--target_dir", str(weights.resolve())],
            cwd=upstream, check=True,
        )
        if not list(weights.glob("*.safetensors")):
            raise ValueError("veRL model export did not produce Hugging Face weights")
        if meta["mode"] == "lora":
            adapter = read_json(weights / "lora_adapter/adapter_config.json")
            if adapter["r"] != 16 or adapter["lora_alpha"] != 32:
                raise ValueError("Saved LoRA adapter rank or alpha differs from the run")
        write_json(output / "checkpoint.json", {
            **{name: data[name] for name in ("cache_sha256", "prepared_sha256",
                                             "model_fingerprints", "template", "numeric_protocol")},
            **({"schedule": data["schedule"]} if "schedule" in data else {"context_id": data["context_id"]}),
            "run_sha256": file_hash(run / "run.json"), "step": step, "trainer_step": trainer_step,
            "method": meta["method"],
            "mode": meta["mode"], "training_seed": meta["training_seed"],
            "weights": {str(path.relative_to(weights)): file_hash(path)
                        for path in sorted(weights.rglob("*")) if path.is_file()},
        })
