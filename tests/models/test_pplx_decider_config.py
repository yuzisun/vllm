# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the pplx-decider and Decision 3.0 config hooks."""

from types import SimpleNamespace

import pytest

from vllm.model_executor.models.config import (
    D3ForSequenceClassificationConfig,
    PplxDeciderForSequenceClassificationConfig,
)

CODES = ["A", "B", "C"]
DECISION = {
    "format_version": 2,
    "codes": CODES,
    "token_ids": [32, 33, 34],
    "temperature": 1.33,
    "attention_mode": "noncausal_full_attention",
    "pooling": "last",
}
JOINT = {
    "version": 4,
    "template": "joint-chunked-readout-v1",
    "marker": "<|fim_suffix|>",
    "readout_offset": 0,
    "separator": "<|fim_middle|>",
}


def _model_config(decision, joint=JOINT, **extra) -> SimpleNamespace:
    text_config = SimpleNamespace()
    hf_config = SimpleNamespace(
        decision_config=decision, joint_config=joint, text_config=text_config, **extra
    )
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=text_config,
        pooler_config=SimpleNamespace(use_activation=None, tok_pooling_type=None),
    )


def test_pplx_decider_contract() -> None:
    model_config = _model_config(DECISION)
    PplxDeciderForSequenceClassificationConfig.verify_and_update_model_config(
        model_config
    )
    # Bidirectional full attention, one label per code, raw code logits.
    assert model_config.hf_config.is_causal is False
    assert model_config.hf_text_config.is_causal is False
    assert model_config.hf_config.id2label == dict(enumerate(CODES))
    assert model_config.pooler_config.use_activation is False
    # Separate mode by default: nothing is read per token.
    assert model_config.pooler_config.tok_pooling_type is None


def test_pplx_decider_isolated_mode() -> None:
    model_config = _model_config(DECISION, pplx_decider_mode="isolated")
    PplxDeciderForSequenceClassificationConfig.verify_and_update_model_config(
        model_config
    )
    # One readout per question marker.
    assert model_config.pooler_config.tok_pooling_type == "STEP"
    assert model_config.hf_config.is_causal is False

    with pytest.raises(ValueError, match="pplx_decider_mode"):
        PplxDeciderForSequenceClassificationConfig.verify_and_update_model_config(
            _model_config(DECISION, pplx_decider_mode="joint")
        )


@pytest.mark.parametrize(
    "decision,joint,error",
    [
        ({**DECISION, "format_version": 1}, JOINT, "vLLM reads version 2"),
        ({**DECISION, "attention_mode": "causal"}, JOINT, "attention_mode"),
        ({**DECISION, "pooling": "mean"}, JOINT, "pooling"),
        ({**DECISION, "temperature": 0}, JOINT, "temperature"),
        ({**DECISION, "token_ids": [32]}, JOINT, "one token id per answer code"),
        (DECISION, {**JOINT, "version": 3}, "unsupported joint_config.json"),
        (DECISION, {**JOINT, "marker": "<|endoftext|>"}, "joint_config.json"),
        (DECISION, None, "need a decision_config.json and a joint_config.json"),
    ],
)
def test_pplx_decider_rejects_unsupported_contracts(decision, joint, error) -> None:
    with pytest.raises(ValueError, match=error):
        PplxDeciderForSequenceClassificationConfig.verify_and_update_model_config(
            _model_config(decision, joint)
        )


@pytest.mark.parametrize("attention_mode", ["causal", "noncausal_full_attention"])
def test_d3_contract_is_unchanged(attention_mode) -> None:
    model_config = _model_config(
        {**DECISION, "format_version": 1, "attention_mode": attention_mode}, None
    )
    D3ForSequenceClassificationConfig.verify_and_update_model_config(model_config)
    assert model_config.hf_config.is_causal is (attention_mode == "causal")
    assert model_config.hf_config.id2label == dict(enumerate(CODES))
    assert model_config.pooler_config.use_activation is False

    with pytest.raises(ValueError, match="vLLM reads version 1"):
        D3ForSequenceClassificationConfig.verify_and_update_model_config(
            _model_config(DECISION, None)
        )
