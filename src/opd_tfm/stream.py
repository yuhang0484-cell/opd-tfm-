"""Inspect cumulative engine output and preserve the sampled trigger token."""

from .numeric import first_hit


class RequestFailure(RuntimeError):
    """Engine did not deliver a complete candidate."""


async def consume_numeric_request(queue, decode, abort, sentinel):
    scanned = 0
    while True:
        output = queue.get_nowait() or await queue.get()
        if output is sentinel:
            raise RequestFailure("Engine stream ended without a final candidate")
        if output.outputs:
            candidate, = output.outputs
            if candidate.finish_reason == "abort":
                raise RequestFailure("Engine aborted the candidate")
            ids = candidate.token_ids
            if len(ids) < scanned:
                raise RequestFailure("Engine output was not cumulative")
            hit = first_hit(ids, decode, scanned)
            if hit is not None:
                if not output.finished:
                    await abort(queue.request_id, internal=True)
                candidate.finish_reason = "numeric_stop"
                return output
            scanned = len(ids)
        if output.finished:
            if not output.outputs or candidate.finish_reason not in {"stop", "length"} or not scanned:
                raise RequestFailure("Engine finished without a complete sampled candidate")
            return output


def trim_numeric_candidate(ids, log_probs, decode):
    hit = first_hit(ids, decode)
    if hit is None:
        raise ValueError("Numeric stop did not identify the triggering token")
    count, display = hit
    return ids[:count], log_probs[:count] if log_probs is not None else None, display
