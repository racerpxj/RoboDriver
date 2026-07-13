import asyncio

import numpy as np
import pytest

from robodriver.core.policies.bc_policy import BCPolicy


def _stub_policy(response, *, rtc_enabled=True):
    policy = BCPolicy(rtc_enabled=rtc_enabled)
    policy._ensure_connected = lambda: None
    captured = {}

    async def fake_infer(payload):
        captured["payload"] = payload
        return response

    policy._infer_async = fake_infer
    policy._run = asyncio.run
    return policy, captured


def test_rtc_request_contains_normalized_leftover_and_delay():
    actions = np.arange(70, dtype=np.float32).reshape(5, 14)
    normalized = actions / 100.0
    policy, captured = _stub_policy(
        {
            "actions": actions,
            "actions_normalized": normalized,
            "server_timing": {"infer_ms": 570.0},
            "rtc": {"enabled": True, "guided": True},
        }
    )
    previous = np.ones((45, 14), dtype=np.float32)

    result = policy.infer(
        {"state": np.zeros(14, dtype=np.float32), "images": {}, "prompt": "task"},
        rtc_context={
            "prev_chunk_left_over": previous,
            "inference_delay": 18,
            "execution_horizon": 28,
        },
    )

    request_rtc = captured["payload"]["rtc"]
    np.testing.assert_array_equal(request_rtc["prev_chunk_left_over"], previous)
    assert request_rtc["inference_delay"] == 18
    assert request_rtc["execution_horizon"] == 28
    np.testing.assert_array_equal(result["actions"], actions)
    np.testing.assert_array_equal(result["actions_normalized"], normalized)


def test_rtc_first_request_has_no_guidance_payload():
    actions = np.zeros((5, 14), dtype=np.float32)
    policy, captured = _stub_policy(
        {"actions": actions, "actions_normalized": actions.copy()}
    )

    policy.infer({"state": np.zeros(14), "images": {}, "prompt": "task"})

    assert "rtc" not in captured["payload"]


def test_rtc_requires_normalized_actions_in_response():
    policy, _ = _stub_policy({"actions": np.zeros((5, 14), dtype=np.float32)})

    with pytest.raises(RuntimeError, match="actions_normalized"):
        policy.infer({"state": np.zeros(14), "images": {}, "prompt": "task"})


def test_rtc_disabled_preserves_legacy_response_shape():
    actions = np.zeros((5, 14), dtype=np.float32)
    policy, captured = _stub_policy(
        {"actions": actions, "actions_normalized": actions.copy()},
        rtc_enabled=False,
    )

    result = policy.infer({"state": np.zeros(14), "images": {}, "prompt": "task"})

    assert set(result) == {"actions"}
    assert "rtc" not in captured["payload"]


def test_rtc_rejects_invalid_old_trajectory_shape():
    actions = np.zeros((5, 14), dtype=np.float32)
    policy, _ = _stub_policy(
        {"actions": actions, "actions_normalized": actions.copy()}
    )

    with pytest.raises(ValueError, match="prev_chunk_left_over"):
        policy.infer(
            {"state": np.zeros(14), "images": {}, "prompt": "task"},
            rtc_context={
                "prev_chunk_left_over": np.zeros(14),
                "inference_delay": 18,
            },
        )
