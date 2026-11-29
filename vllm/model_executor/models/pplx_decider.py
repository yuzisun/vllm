# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""pplx-decider (perplexity-ai/pplx-decider-v1.3): a Qwen3.5 backbone with an
answer-code readout.

The checkpoint has the layout of Decision 3.0: a bare `Qwen3_5Model`, its
readout in `readout.safetensors`, one row per answer code, and a
`decision_config.json`. It adds a `joint_config.json` that declares its own
prompt protocol, which `PplxDeciderStrategy` writes. The weights, the readout
and the last-token classify head are Decision 3.0's. Images are read at up to
the `max_pixels` of the checkpoint's `decision_config.json`; the checkpoints
were not trained on video, which `PplxDeciderStrategy` does not accept.
`PplxDeciderForSequenceClassificationConfig` applies the checkpoint's contract.

With `--hf-overrides '{"pplx_decider_mode": "isolated"}'` the model also runs
the checkpoint's `isolated` layout, one sequence per request read at each
question's marker; see `pplx_decider_isolated`.
"""

from transformers.models.qwen3_vl import Qwen3VLProcessor

from vllm.config import VllmConfig
from vllm.multimodal import MULTIMODAL_REGISTRY

from .d3 import D3ForSequenceClassification, D3ProcessingInfo
from .interfaces_base import default_pooling_type
from .qwen3_vl import Qwen3VLDummyInputsBuilder, Qwen3VLMultiModalProcessor

# The image bounds of the checkpoint runtime: at least 65,536 pixels, at most the
# decision_config.json `max_pixels`, else 262,144 (text-trained checkpoints).
MIN_PIXELS = 65_536
LEGACY_MAX_PIXELS = 262_144


class PplxDeciderProcessingInfo(D3ProcessingInfo):
    def get_hf_processor(self, **kwargs: object) -> Qwen3VLProcessor:
        processor = super().get_hf_processor(**kwargs)
        decision = self.get_hf_config().decision_config
        processor.image_processor.size = {
            "shortest_edge": MIN_PIXELS,
            "longest_edge": int(decision.get("max_pixels") or LEGACY_MAX_PIXELS),
        }
        return processor


@default_pooling_type(seq_pooling_type="LAST")
@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=PplxDeciderProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class PplxDeciderForSequenceClassification(D3ForSequenceClassification):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        hf_config = vllm_config.model_config.hf_config
        if getattr(hf_config, "pplx_decider_mode", "separate") == "isolated":
            # The model runner asks the model for its state class.
            self.get_model_state_cls = _isolated_model_state_cls


def _isolated_model_state_cls():
    from .pplx_decider_isolated import PplxDeciderIsolatedModelState

    return PplxDeciderIsolatedModelState
