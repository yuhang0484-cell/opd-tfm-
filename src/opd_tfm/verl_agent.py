"""Single-turn, text-only veRL agent that forwards the raw sampled response."""

import logging
import math
import time
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput

from .artifacts import object_hash
from .prompt import prompt_ids

logger = logging.getLogger(__name__)


class NumericAgent(AgentLoopBase):
    async def run(self, sampling_params, priority=0, **kwargs):
        row = kwargs["extra_info"]
        ids = prompt_ids(self.tokenizer, list(kwargs["raw_prompt"]))
        if len(ids) > self.rollout_config.prompt_length or object_hash(ids) != row["prompt_sha256"]:
            raise ValueError(f"Rollout prompt mismatch context={row['context_id']} row={row['row_id']}")
        request_id = uuid4().hex
        start = time.monotonic()
        try:
            result = await self.server_manager.generate(
                request_id=request_id, prompt_ids=ids, sampling_params=sampling_params, priority=int(priority),
            )
            size = len(result.token_ids)
            has_log_probs = result.log_probs is not None
            if not (0 < size <= self.rollout_config.response_length
                    and result.extra_fields["opd_completion_tokens"] == size
                    and (not sampling_params.get("logprobs") or has_log_probs)
                    and (not has_log_probs or (len(result.log_probs) == size
                         and all(math.isfinite(value) for value in result.log_probs)))):
                raise ValueError("Incomplete sampled response or log probabilities")
        except Exception:
            logger.exception("Failed rollout context=%s row=%s request=%s",
                             row["context_id"], row["row_id"], request_id)
            raise
        return AgentLoopOutput(
            prompt_ids=ids, response_ids=result.token_ids, response_mask=[1] * size,
            response_logprobs=result.log_probs, num_turns=2, extra_fields=result.extra_fields,
            metrics=AgentLoopMetrics(generate_sequences=time.monotonic() - start,
                                     num_preempted=result.num_preempted if result.num_preempted is not None else -1),
        )
