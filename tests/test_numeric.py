import unittest
from decimal import Decimal
from types import SimpleNamespace

from opd_tfm.numeric import domain_for, finish, round_display, score
from opd_tfm.stream import RequestFailure, consume_numeric_request, trim_numeric_candidate


class NumericTests(unittest.TestCase):
    def setUp(self):
        self.concrete = domain_for("uci-concrete-165")
        self.synthetic = domain_for("synthetic")

    def test_natural_eos_and_bad_finishes(self):
        for text, expected in ((" 37\n", "37.00"), ("37.5", "37.50")):
            self.assertEqual(finish(text, "eos", self.concrete).display, expected)
        for text in ("37.", "answer 37", "1e2", "NaN"):
            self.assertEqual(finish(text, "eos", self.concrete).status, "invalid_text")
        self.assertEqual(finish("37", "length", self.concrete).status, "length")
        self.assertEqual(finish("-37", "eos", self.concrete).status, "out_of_range")
        self.assertEqual(finish("  -37.502", "numeric_stop", self.synthetic).display, "-37.50")
        self.assertEqual(round_display("1.005"), "1.01")

    def test_reward_keeps_teacher_precision_and_invalid_below_range(self):
        teacher = Decimal("10.003")
        rewards = [score(finish(value, "numeric_stop", self.concrete), teacher, self.concrete)
                   for value in ["10.00", "11.00", "12.00"]]
        self.assertEqual(rewards, [-0.003, -0.997, -1.997])
        invalid = score(finish("number", "eos", self.concrete), teacher, self.concrete)
        lowest_valid = score(finish("999.99", "numeric_stop", self.concrete), teacher, self.concrete)
        self.assertLess(invalid, lowest_valid)
        self.assertEqual(
            score(finish("9.00", "numeric_stop", self.concrete), 10, self.concrete),
            score(finish("11.00", "numeric_stop", self.concrete), 10, self.concrete),
        )


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_coalesced_chunk_aborts_at_first_trigger(self):
        def decode(ids):
            return "".join([" 37", ".", "502", " extra"][index] for index in ids)

        candidate = SimpleNamespace(token_ids=[0, 1, 2, 3], finish_reason=None)
        first = SimpleNamespace(token_ids=[0, 1], finish_reason=None)
        outputs = iter([SimpleNamespace(outputs=[part], finished=False) for part in [first, candidate]])
        queue = SimpleNamespace(get_nowait=lambda: next(outputs), request_id="internal")
        aborted = []

        async def abort(request_id, *, internal):
            aborted.append((request_id, internal))

        result = await consume_numeric_request(queue, decode, abort, object())
        self.assertEqual(aborted, [("internal", True)])
        self.assertEqual(result.outputs[0].finish_reason, "numeric_stop")
        ids, logprobs, display = trim_numeric_candidate(candidate.token_ids, [-1, -2, -3, -4], decode)
        self.assertEqual((ids, logprobs, display), ([0, 1, 2], [-1, -2, -3], "37.50"))
        self.assertEqual(decode(ids), " 37.502")

    async def test_engine_abort_is_never_a_numeric_candidate(self):
        candidate = SimpleNamespace(token_ids=[0], finish_reason="abort")
        queue = SimpleNamespace(get_nowait=lambda: SimpleNamespace(outputs=[candidate], finished=True))
        with self.assertRaisesRegex(RequestFailure, "aborted"):
            await consume_numeric_request(queue, lambda _: "37.50", None, object())
