"""Construct and launch matched, resumable single-node veRL training runs."""

import fcntl
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from itertools import islice
from pathlib import Path

from . import reward
from .artifacts import file_hash, read_json, write_json
from .export import model_identity, read_export
from .prompt import CHAT_OPTIONS
from .runtime import VERL_COMMIT, check_verl
from .teacher import load_cache

ROOT = Path(__file__).resolve().parents[2]
PPO_EPOCHS = 1


def hydra_value(value):
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, list):
        return "[" + ",".join(hydra_value(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def make_plan(args, manifest):
    schedule = manifest.get("schedule")
    profile_name = args.profile or ("main" if schedule else "smoke")
    if args.method == "sft" and profile_name not in {"smoke", "main"}:
        raise ValueError("SFT supports the smoke and main profiles")
    # Resolve SFT's existing profile separately so its saved run configuration remains resumable.
    profile_key = "sft-main" if args.method == "sft" and profile_name == "main" else profile_name
    profile = read_json(ROOT / "configs/profiles.json")[profile_key]
    rollouts = getattr(args, "rollouts_per_query", None)
    if rollouts is not None:
        if args.method != "grpo" or rollouts < 2:
            raise ValueError("--rollouts-per-query requires GRPO and at least two candidates")
        profile["K"] = rollouts
    b, k, m = (profile[key] for key in ("B", "K", "M"))
    if args.gpus < 1 or args.steps < 1 or args.save_every < 1:
        raise ValueError("GPU count, training steps and checkpoint frequency must be positive")
    if b > manifest["counts"]["adapt"]:
        raise ValueError("Train batch exceeds available adaptation queries")
    if schedule is not None and (b != schedule["queries_per_round"] or args.steps > schedule["rounds"]):
        raise ValueError("Training batch size and requested steps must fit the prepared context schedule")
    if args.method == "grpo":
        if not (b % m == 0 and (m * k) % args.gpus == 0 and (b * k) % args.gpus == 0):
            raise ValueError("GRPO requires B divisible by M and sampled minibatches divisible by actor DP")
        if args.cache is None:
            raise ValueError("GRPO requires its teacher cache directory")
    elif b % args.gpus:
        raise ValueError("SFT batch must be divisible by the GPU count")
    if args.lr is None and args.method == "sft":
        raise ValueError("Specify the SFT learning rate selected for this run with --lr")
    lr = args.lr if args.lr is not None else (1e-5 if args.mode == "lora" else 5e-7)
    if not 0 < lr < 1:
        raise ValueError("Learning rate must be between zero and one")
    if not (0 < args.temperature <= 2 and 0 < args.rollout_memory < 1 and args.max_num_seqs >= 1):
        raise ValueError("Invalid rollout temperature, memory fraction or concurrency")
    path = args.data.resolve(strict=True)
    out = args.out.resolve()
    train = path / f"{args.method}-adapt.parquet"
    val = path / f"{args.method}-val.parquet"
    prefix = "actor_rollout_ref." if args.method == "grpo" else ""
    namespace = f"{prefix}model"
    values = {
        f"{namespace}.path": args.model.resolve(strict=True),
        f"{namespace}.enable_gradient_checkpointing": True,
        f"{namespace}.lora_rank": 16 if args.mode == "lora" else 0,
        f"{namespace}.lora_alpha": 32,
        f"{namespace}.target_modules": "all-linear",
        "data.train_files": str(train),
        "data.val_files": str(val),
        "data.train_batch_size": b,
        "data.truncation": "error",
        "trainer.logger": ["console"],
        "trainer.project_name": "opd-tabpfn",
        "trainer.experiment_name": out.name,
        "trainer.default_local_dir": out / "checkpoints",
        "trainer.n_gpus_per_node": args.gpus,
        "trainer.total_training_steps": args.steps,
        "trainer.total_epochs": 1 if schedule is not None else args.steps,
        "trainer.save_freq": args.save_every,
    }
    if schedule is not None:
        shuffle_key = "data.shuffle" if args.method == "grpo" else "+data.shuffle"
        values[shuffle_key] = False
    if args.mode == "lora":
        engine = "actor_rollout_ref.actor.fsdp_config" if args.method == "grpo" else "engine"
        values[f"{engine}.model_dtype"] = "bf16"
    if args.method == "grpo":
        prompt_limit, response_limit = manifest["prompt_limit"], manifest["response_limit"]
        values.update({
            "data.seed": args.seed,
            "data.max_prompt_length": prompt_limit,
            "data.max_response_length": response_limit,
            "data.filter_overlong_prompts": False,
            "+data.apply_chat_template_kwargs.enable_thinking": CHAT_OPTIONS["enable_thinking"],
            "algorithm.adv_estimator": "grpo",
            "algorithm.norm_adv_by_std_in_grpo": profile["normalize_std"],
            "algorithm.use_kl_in_reward": False,
            "algorithm.rollout_correction.bypass_mode": False,
            "actor_rollout_ref.actor.strategy": "fsdp2",
            "actor_rollout_ref.actor.fsdp_config.strategy": "fsdp2",
            "actor_rollout_ref.actor.fsdp_config.seed": args.seed,
            "actor_rollout_ref.actor.optim.lr": lr,
            "actor_rollout_ref.actor.use_kl_loss": False,
            "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
            "actor_rollout_ref.actor.ppo_epochs": PPO_EPOCHS,
            "actor_rollout_ref.actor.clip_ratio": 0.2,
            "actor_rollout_ref.actor.ppo_mini_batch_size": m,
            "actor_rollout_ref.actor.use_dynamic_bsz": False,
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
            "actor_rollout_ref.rollout.name": "vllm",
            "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
            "actor_rollout_ref.rollout.n": k,
            "actor_rollout_ref.rollout.seed": args.seed,
            "actor_rollout_ref.rollout.temperature": args.temperature,
            "actor_rollout_ref.rollout.top_k": -1,
            "actor_rollout_ref.rollout.top_p": 1.0,
            "actor_rollout_ref.rollout.calculate_log_probs": True,
            "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz": False,
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
            "actor_rollout_ref.rollout.max_model_len": prompt_limit + response_limit,
            "actor_rollout_ref.rollout.max_num_seqs": args.max_num_seqs,
            "actor_rollout_ref.rollout.gpu_memory_utilization": args.rollout_memory,
            "actor_rollout_ref.rollout.agent.default_agent_loop": "opd_numeric",
            "actor_rollout_ref.rollout.agent.agent_loop_config_path": ROOT / "configs/numeric_agent.yaml",
            "reward.custom_reward_function.path": Path(reward.__file__),
            "reward.custom_reward_function.name": "compute_score",
            "+reward.custom_reward_function.reward_kwargs.cache_dir": args.cache.resolve(strict=True),
            "+reward.custom_reward_function.reward_kwargs.cache_sha256": manifest["cache_sha256"],
            "trainer.v1.trainer_mode": "sync",
            "trainer.val_before_train": False,
            "trainer.test_freq": -1,
            "trainer.v1.sampler.sync_refill_failed_groups": False,
        })
        module = "verl.trainer.main_ppo"
        entry = [sys.executable, "-m", module]
    else:
        values.update({
            "data.custom_cls.path": Path(__file__).with_name("verl_sft_data.py"),
            "data.custom_cls.name": "CompletionDataset",
            "data.use_dynamic_bsz": False,
            "data.micro_batch_size_per_gpu": 1,
            "data.max_length": manifest["sft_max"],
            "engine.strategy": "fsdp2",
            "engine.seed": args.seed,
            "optim.lr": lr,
            "trainer.seed": args.seed,
        })
        module = "verl.trainer.sft_trainer"
        entry = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                 "--nproc_per_node", str(args.gpus), "-m", module]
    return module, entry, [f"{key}={hydra_value(value)}" for key, value in values.items()], profile


def planned_budget(args, manifest, profile):
    """Report the actual prepared prefix and the configured optimization budget."""
    import pyarrow.parquet as pq

    schedule = manifest.get("schedule")
    if schedule is None:
        raise ValueError("The budget report requires an ordered prepared context schedule")
    batch_size = profile["B"]
    count = args.steps * batch_size
    pool_size = manifest["counts"]["adapt"]
    train = pq.ParquetFile(args.data / "sft-adapt.parquet")
    columns = ["row_id", "context_id", "round", "prompt_length"]
    batches = train.iter_batches(batch_size=min(256, count), columns=columns)
    rows = (row for batch in batches for row in batch.to_pylist())
    queries, contexts = set(), set()
    prompt_tokens = consumed = 0
    for index, row in enumerate(islice(rows, count)):
        if row["round"] != index // batch_size + 1:
            raise ValueError("Training Parquet does not follow the prepared round order")
        queries.add(row["row_id"])
        contexts.add(row["context_id"])
        prompt_tokens += row["prompt_length"]
        consumed += 1
    if consumed != count:
        raise ValueError("Training Parquet has fewer rows than the requested context rounds")
    grpo = args.method == "grpo"
    candidates = profile["K"] if grpo else 0
    updates_per_round = batch_size // profile["M"] * PPO_EPOCHS if grpo else 1
    return {
        "dataset": manifest["dataset"], "method": args.method, "mode": args.mode,
        "context_rounds": args.steps, "prepared_rounds": schedule["rounds"],
        "prepared_schedule_passes": args.steps / schedule["rounds"],
        "unique_contexts": len(contexts), "queries_per_round": batch_size, "query_occurrences": count,
        "unique_query_rows": len(queries), "adaptation_pool_rows": pool_size,
        "adaptation_pool_coverage": len(queries) / pool_size, "query_occurrences_per_pool_row": count / pool_size,
        "ppo_epochs_per_rollout": PPO_EPOCHS if grpo else None,
        "optimizer_updates_per_round": updates_per_round, "optimizer_updates": args.steps * updates_per_round,
        "rollout_batches": args.steps if grpo else 0, "rollouts_per_query": candidates,
        "rollout_candidates": count * candidates, "query_prompt_tokens": prompt_tokens,
        "rollout_prompt_tokens_before_cache_reuse": prompt_tokens * candidates,
        "rollout_completion_token_cap": count * candidates * manifest["response_limit"],
    }


def _state(directory, **values):
    temporary = directory / ".state.json"
    write_json(temporary, values)
    temporary.replace(directory / "state.json")


def _latest(directory):
    checkpoint = directory / "checkpoints"
    marker = checkpoint / "latest_checkpointed_iteration.txt"
    if marker.is_file():
        step = int(marker.read_text().strip())
        path = checkpoint / f"global_step_{step}"
        if path.is_dir():
            return path
    return None


def train(args):
    data_dir = args.data.resolve(strict=True)
    manifest = read_export(data_dir)
    module, entry, overrides, profile = make_plan(args, manifest)
    if args.print_command:
        import shlex

        print(shlex.join(entry + overrides))
        return
    if getattr(args, "print_budget", False):
        print(json.dumps(planned_budget(args, manifest, profile), indent=2))
        return

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < args.gpus:
        raise RuntimeError(f"This training run requires {args.gpus} visible NVIDIA CUDA devices")
    if model_identity(args.model) != manifest["model_fingerprints"]:
        raise ValueError("The base model and tokenizer differ from the training export")
    upstream = check_verl(args.verl)
    hook = [sys.executable, str(ROOT / "integrations/install_verl_hook.py"), str(upstream)]
    schedule = manifest.get("schedule")
    if args.method == "grpo" or schedule is not None:
        subprocess.run(hook + ["--check", "--method", args.method], check=True)
    if args.method == "grpo":
        metadata, _ = load_cache(args.cache)
        if (metadata["predictions_sha256"] != manifest["cache_sha256"]
                or metadata.get("schedule_sha256") != (schedule["sha256"] if schedule else None)):
            raise ValueError("GRPO cache does not match the training export")
    budget = planned_budget(args, manifest, profile) if schedule is not None else None
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provenance = {
            "method": args.method, "mode": args.mode, "profile": profile, "training_seed": args.seed,
            "export_sha256": file_hash(data_dir / "manifest.json"), "export": manifest, "verl_revision": VERL_COMMIT,
            "overrides": overrides, "versions": {name: version(name) for name in
                ("torch", "transformers", "pyarrow", "peft", "vllm")},
            "host": {"platform": platform.platform(), "cuda": torch.version.cuda,
                     "gpus": [{"name": torch.cuda.get_device_name(i),
                               "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
                              for i in range(args.gpus)]},
        }
        if args.resume:
            if read_json(out / "run.json") != provenance:
                raise ValueError("Resume requires the same resolved inputs, configuration and runtime")
            latest = _latest(out)
            if latest is None or int(latest.name.rsplit("_", 1)[-1]) >= args.steps:
                raise ValueError("Resume requires a complete checkpoint strictly before the configured end of the run")
            resume = ["trainer.resume_mode=resume_path", f"trainer.resume_from_path={hydra_value(latest)}"]
        else:
            latest = None
            resume = ["trainer.resume_mode=disable"]
            write_json(out / "run.json", provenance)
        if budget is not None:
            write_json(out / "budget.json", budget)
        command = entry + overrides + resume
        config_command = [sys.executable, "-m", module, *overrides, *resume, "--cfg", "job", "--resolve"]
        start = time.time()
        _state(out, status="running", started_at=start, resumed_from=str(latest) if latest else None)
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        try:
            with (out / "trainer.log").open("a", buffering=1) as log:
                log.write(f"\n=== {args.method} {'resume' if args.resume else 'start'} at {start} ===\n")
                config = subprocess.run(config_command, cwd=upstream, env=env,
                                        stdout=subprocess.PIPE, stderr=log, text=True, check=True)
                (out / ("resolved-resume.yaml" if args.resume else "resolved.yaml")).write_text(config.stdout)
                with subprocess.Popen(command, cwd=upstream, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True) as child:
                    try:
                        for line in child.stdout:
                            log.write(line)
                            print(line, end="", flush=True)
                        code = child.wait()
                    except BaseException:
                        child.terminate()
                        raise
                if code:
                    raise subprocess.CalledProcessError(code, command)
            checkpoint = _latest(out)
            if checkpoint is None or int(checkpoint.name.rsplit("_", 1)[-1]) != args.steps:
                raise RuntimeError("Trainer exited without the expected final checkpoint")
        except BaseException as error:
            checkpoint = _latest(out)
            _state(out, status="failed", error=str(error), wall_seconds=time.time() - start,
                   latest_checkpoint=str(checkpoint) if checkpoint else None)
            raise
        _state(out, status="completed", wall_seconds=time.time() - start, latest_checkpoint=str(checkpoint))
