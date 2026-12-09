"""Pinned veRL v0.10.0 vLLM request-consumer extension."""

import asyncio
import logging
from uuid import uuid4

from vllm.outputs import STREAM_FINISHED
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.exceptions import EngineDeadError
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

from .stream import RequestFailure, consume_numeric_request, trim_numeric_candidate

logger = logging.getLogger(__name__)


class NumericServer(vLLMHttpServer):
    async def generate(self, prompt_ids, sampling_params, request_id, **kwargs):
        # The sync trainer cannot update weights while this request is still in flight.
        for attempt in range(2):
            candidate_id = request_id if attempt == 0 else f"{request_id}-retry-{uuid4().hex}"
            try:
                output = await super().generate(prompt_ids, dict(sampling_params), candidate_id, **kwargs)
                if output.stop_reason == "aborted":
                    raise RequestFailure("Request rejected before completing")
                return output
            except (RequestFailure, EngineDeadError):
                logger.exception("OPD generation failed request=%s attempt=%s", candidate_id, attempt + 1)
                if attempt == 1:
                    raise

    def _preprocess_sampling_params(self, sampling_params):
        if sampling_params.get("logprobs") not in (None, 0) or sampling_params.get("n", 1) != 1:
            raise ValueError("OPD requires one candidate per request and sampled-token log probabilities")
        sampling_params["output_kind"] = RequestOutputKind.CUMULATIVE

    def _decode(self, ids):
        return self.model_config.tokenizer.decode(list(ids), skip_special_tokens=True,
                                                  clean_up_tokenization_spaces=False)

    async def _generate_admitted(
        self, prompt, sampling_params, request_id, lora_request, priority, data_parallel_rank=None,
    ):
        queue = None
        try:
            queue = await self.engine.add_request(
                request_id, prompt, sampling_params, lora_request=lora_request, priority=priority,
                data_parallel_rank=data_parallel_rank,
            )
        except (ValueError, EngineDeadError):
            raise
        except Exception as failure:
            raise RequestFailure(f"Engine could not admit request {request_id}") from failure
        finally:
            self._admitting -= 1

        try:
            return await consume_numeric_request(queue, self._decode, self.engine.abort, STREAM_FINISHED)
        except (Exception, asyncio.CancelledError) as failure:
            if not isinstance(failure, EngineDeadError):
                try:
                    await self.engine.abort(queue.request_id, internal=True)
                except Exception:
                    logger.debug("Cleanup failed for request %s", request_id, exc_info=True)
            if isinstance(failure, (asyncio.CancelledError, EngineDeadError, RequestFailure)):
                raise
            raise RequestFailure(f"Response stream failed for request {request_id}") from failure
        finally:
            queue.close()

    def _postprocess_output(self, output, final_res, sampling_params):
        if output.stop_reason == "aborted":
            return output
        reason = {"completed": "eos", "length": "length", "numeric_stop": "numeric_stop"}[output.stop_reason]
        if output.log_probs is not None and len(output.log_probs) != len(output.token_ids):
            raise ValueError("vLLM sampled token and log probability counts differ")
        output.extra_fields["opd_sampled_tokens"] = len(output.token_ids)
        if reason == "numeric_stop":
            tokens, log_probs, display = trim_numeric_candidate(output.token_ids, output.log_probs, self._decode)
            output.token_ids = tokens
            output.log_probs = log_probs
            output.extra_fields["opd_numeric_display"] = display
        output.extra_fields.update(opd_stop_reason=reason, opd_completion_tokens=len(output.token_ids))
        return output
