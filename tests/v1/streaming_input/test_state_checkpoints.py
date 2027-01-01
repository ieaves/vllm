# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streaming-session state checkpoints on a tiny Gated DeltaNet hybrid, through
the real engine core, scheduler, block copies and model runner on CPU.

A session that decodes provisional tokens and rewinds to a checkpoint must
continue exactly like a session that never saw them.
"""

import os

import pytest
import torch

import vllm.platforms.cpu as cpu_platform
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.exceptions import VLLMValidationError
from vllm.platforms import current_platform
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu(), reason="drives the CPU model runner"
)

HEADER = list(range(5, 45))
PROVISIONAL = [100, 101, 102, 103, 104, 105, 106]
NEXT = [200, 201, 202, 203, 204, 205, 206]
DECODE = 6


@pytest.fixture(scope="module")
def tiny_hybrid(tmp_path_factory) -> str:
    """Write a random 4-layer Qwen3.5 hybrid: three GDN layers, one attention."""
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3_5TextConfig(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
        ],
        max_position_embeddings=4096,
        tie_word_embeddings=False,
        eos_token_id=1023,
        bos_token_id=1022,
        pad_token_id=0,
    )
    config.architectures = ["Qwen3_5ForCausalLM"]
    torch.manual_seed(0)
    model = transformers.Qwen3_5ForCausalLM(config).to(torch.bfloat16)
    with torch.no_grad():
        for param in model.parameters():
            if param.dim() >= 2:
                param.normal_(0, 0.08)
    path = tmp_path_factory.mktemp("tiny-hybrid")
    model.save_pretrained(path)
    return str(path)


class SessionDriver:
    """Drive streaming sessions through one in-process engine core and record
    each request's logits per step."""

    def __init__(self, model: str, **engine_kwargs) -> None:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        self.llm = LLM(
            model=model,
            dtype="bfloat16",
            skip_tokenizer_init=True,
            enable_prefix_caching=False,
            max_model_len=2048,
            enforce_eager=True,
            **engine_kwargs,
        )
        engine = self.llm.llm_engine
        self.engine = engine
        self.core = engine.engine_core.engine_core
        self.scheduler = self.core.scheduler
        self.tasks = engine.get_supported_tasks()
        self.logits: dict[str, list[torch.Tensor]] = {}
        runner = self.core.model_executor.driver_worker.worker.model_runner
        model_fn = runner.model.compute_logits
        sample_fn = runner.sample
        batch_req_ids: list[str] = []

        def sample(hidden_states, input_batch, grammar_output):
            batch_req_ids[:] = input_batch.req_ids
            return sample_fn(hidden_states, input_batch, grammar_output)

        def compute_logits(hidden_states, *args, **kwargs):
            out = model_fn(hidden_states, *args, **kwargs)
            for req_id, row in zip(batch_req_ids, out, strict=True):
                self.logits.setdefault(req_id, []).append(row.float().clone())
            return out

        runner.sample = sample
        runner.model.compute_logits = compute_logits

    def append(
        self,
        session: str,
        token_ids: list[int],
        max_tokens: int,
        *,
        checkpoint_after: int | None = None,
        rewind_to_checkpoint: int | None = None,
        stop_token_ids: list[int] | None = None,
    ) -> str:
        """Send one input chunk to a session and return its engine request id."""
        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            detokenize=False,
            stop_token_ids=stop_token_ids,
        )
        request = self.engine.input_processor.process_inputs(
            session,
            TokensPrompt(prompt_token_ids=token_ids),
            params,
            self.tasks,
            resumable=True,
            checkpoint_after=checkpoint_after,
            rewind_to_checkpoint=rewind_to_checkpoint,
        )
        req, wave = self.core.preprocess_add_request(request)
        self.core.add_request(req, wave)
        return req.request_id

    def run(self, request_ids: list[str]) -> dict[str, tuple[list[int], list]]:
        """Step until every session parks; return its sampled ids and logits."""
        sampled: dict[str, list[int]] = {r: [] for r in request_ids}
        for r in request_ids:
            self.logits[r] = []
        for _ in range(500):
            outputs, _ = self.core.step_fn()
            for engine_outputs in (outputs or {}).values():
                for out in engine_outputs.outputs:
                    if out.request_id in sampled:
                        sampled[out.request_id].extend(out.new_token_ids)
            if not self.core.batch_queue and all(
                self.scheduler.requests[r].status
                == RequestStatus.WAITING_FOR_STREAMING_REQ
                for r in request_ids
            ):
                return {r: (sampled[r], list(self.logits[r])) for r in request_ids}
        raise AssertionError("sessions did not park")


def bitwise_equal(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def test_rewind_matches_a_session_that_never_decoded(tiny_hybrid):
    driver = SessionDriver(tiny_hybrid, max_num_seqs=4, num_state_checkpoints=1)

    ref = driver.append("ref", HEADER, 1)
    driver.run([ref])
    driver.append("ref", NEXT, DECODE)
    ref_ids, ref_logits = driver.run([ref])[ref]

    rb = driver.append("rb", HEADER, 1, checkpoint_after=0)
    driver.run([rb])
    driver.append("rb", PROVISIONAL, DECODE)
    provisional_ids, _ = driver.run([rb])[rb]
    driver.append("rb", NEXT, DECODE, rewind_to_checkpoint=0)
    rb_ids, rb_logits = driver.run([rb])[rb]

    ctl = driver.append("ctl", HEADER, 1)
    driver.run([ctl])
    driver.append("ctl", PROVISIONAL, DECODE)
    driver.run([ctl])
    driver.append("ctl", NEXT, DECODE)
    ctl_ids, ctl_logits = driver.run([ctl])[ctl]

    assert len(provisional_ids) == DECODE
    assert rb_ids == ref_ids
    assert bitwise_equal(rb_logits, ref_logits)
    assert not bitwise_equal(ctl_logits, ref_logits)
    session = driver.scheduler.requests[rb]
    assert session.num_tokens == len(HEADER) + len(NEXT) + DECODE
    assert session.state_checkpoints[0].position == len(HEADER)


def test_concurrent_sessions_rewind_independently(tiny_hybrid):
    """Eight sessions share each batch; each decodes its own provisional chunk,
    rewinds, and must match its own reference run in the same batches."""
    n = 8
    driver = SessionDriver(tiny_hybrid, max_num_seqs=2 * n, num_state_checkpoints=2)
    headers = [[5 + i] + HEADER for i in range(n)]
    nexts = [[300 + i] + NEXT for i in range(n)]
    provisional = [[400 + i] + PROVISIONAL for i in range(n)]

    rbs = [
        driver.append(f"rb{i}", headers[i], 1, checkpoint_after=i % 2) for i in range(n)
    ]
    refs = [driver.append(f"ref{i}", headers[i], 1) for i in range(n)]
    driver.run(rbs + refs)

    # Half the sessions decode a provisional chunk, the other half two in a
    # row, saving the first into their second slot.
    for i in range(n):
        driver.append(
            f"rb{i}",
            provisional[i],
            DECODE,
            checkpoint_after=1 - i % 2 if i >= n // 2 else None,
        )
    driver.run(rbs)
    for i in range(n // 2, n):
        driver.append(f"rb{i}", PROVISIONAL[::-1], DECODE)
    driver.run(rbs[n // 2 :])

    for i in range(n):
        driver.append(f"rb{i}", nexts[i], DECODE, rewind_to_checkpoint=i % 2)
        driver.append(f"ref{i}", nexts[i], DECODE)
    results = driver.run(rbs + refs)

    for rb, ref in zip(rbs, refs, strict=True):
        rb_ids, rb_logits = results[rb]
        ref_ids, ref_logits = results[ref]
        assert rb_ids == ref_ids
        assert len(rb_logits) == len(ref_logits) == DECODE
        for x, y in zip(rb_logits, ref_logits):
            torch.testing.assert_close(x, y, atol=1e-2, rtol=0)


def test_rewind_queued_behind_a_save_is_deferred(tiny_hybrid):
    """A save at park and a rewind to another slot in the same step would chain
    block copies; the rewind waits one step and the result is still exact."""
    driver = SessionDriver(tiny_hybrid, max_num_seqs=4, num_state_checkpoints=2)

    ref = driver.append("ref", HEADER, 1)
    driver.run([ref])
    driver.append("ref", NEXT, DECODE)
    ref_ids, ref_logits = driver.run([ref])[ref]

    rb = driver.append("rb", HEADER, 1, checkpoint_after=0)
    driver.run([rb])
    driver.append("rb", PROVISIONAL, DECODE, checkpoint_after=1)
    # Queued while the provisional chunk runs: applied when it parks, in the
    # same step as the save into slot 1.
    driver.append("rb", NEXT, DECODE, rewind_to_checkpoint=0)
    driver.run([rb])
    session = driver.scheduler.requests[rb]
    assert driver.scheduler._deferred_session_updates == [session]
    rb_ids, rb_logits = driver.run([rb])[rb]
    assert not session.streaming_queue
    assert not driver.scheduler._deferred_session_updates

    assert rb_ids == ref_ids
    assert bitwise_equal(rb_logits, ref_logits)
    assert set(session.state_checkpoints) == {0}


def test_rewind_to_a_lost_checkpoint_recomputes(tiny_hybrid):
    """A checkpoint whose block was freed, as by preemption, is replayed from
    the session's first token instead of restored."""
    driver = SessionDriver(tiny_hybrid, max_num_seqs=4, num_state_checkpoints=1)

    ref = driver.append("ref", HEADER, 1)
    driver.run([ref])
    driver.append("ref", NEXT, DECODE)
    ref_ids, ref_logits = driver.run([ref])[ref]

    rb = driver.append("rb", HEADER, 1, checkpoint_after=0)
    driver.run([rb])
    driver.append("rb", PROVISIONAL, DECODE)
    driver.run([rb])
    session = driver.scheduler.requests[rb]
    session.state_checkpoints[0].resident = False
    driver.append("rb", NEXT, DECODE, rewind_to_checkpoint=0)
    rb_ids, rb_logits = driver.run([rb])[rb]

    assert rb_ids == ref_ids
    assert session.num_tokens == len(HEADER) + len(NEXT) + DECODE
    # One prefill over the whole history rounds differently from the
    # reference's two chunks in bfloat16.
    for x, y in zip(rb_logits, ref_logits, strict=True):
        torch.testing.assert_close(x, y, atol=0.1, rtol=0)


def test_checkpoint_slot_is_validated(tiny_hybrid):
    driver = SessionDriver(tiny_hybrid, max_num_seqs=2, num_state_checkpoints=1)
    with pytest.raises(VLLMValidationError, match="state checkpoint"):
        driver.append("s", HEADER, 1, checkpoint_after=1)


@pytest.mark.parametrize(
    "async_scheduling",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.xfail(
                strict=True,
                reason="on a stop, async scheduling backs off the in-flight decode "
                "step by count, but that step has already fed the stop token into "
                "the recurrent state",
            ),
        ),
    ],
)
def test_session_state_excludes_the_dropped_stop_token(
    tiny_hybrid, monkeypatch, async_scheduling
):
    if async_scheduling:
        # The CPU platform turns async scheduling off; force it back on.
        update_config = cpu_platform.CpuPlatform.check_and_update_config.__func__

        def keep_async(cls, vllm_config):
            update_config(cls, vllm_config)
            vllm_config.scheduler_config.async_scheduling = True

        monkeypatch.setattr(
            cpu_platform.CpuPlatform,
            "check_and_update_config",
            classmethod(keep_async),
        )
    driver = SessionDriver(
        tiny_hybrid, max_num_seqs=4, async_scheduling=async_scheduling
    )
    scheduler_config = driver.engine.vllm_config.scheduler_config
    assert scheduler_config.async_scheduling == async_scheduling
    monkeypatch.undo()
    reference = SessionDriver(tiny_hybrid, max_num_seqs=4)

    def stream(d: SessionDriver, stop: int) -> tuple[list[int], list]:
        s = d.append("s", HEADER, 1)
        d.run([s])
        d.append("s", NEXT, DECODE, stop_token_ids=[stop])
        stopped_ids, _ = d.run([s])[s]
        d.append("s", [stopped_ids[-1]] + PROVISIONAL, DECODE)
        return d.run([s])[s]

    probe = reference.append("probe", HEADER + NEXT, DECODE)
    stop = reference.run([probe])[probe][0][2]
    ref_ids, ref_logits = stream(reference, stop)
    ids, logits = stream(driver, stop)

    assert ids == ref_ids
    for x, y in zip(logits, ref_logits, strict=True):
        torch.testing.assert_close(x, y, atol=1e-3, rtol=0)
