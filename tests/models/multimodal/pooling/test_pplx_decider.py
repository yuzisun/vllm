# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""pplx-decider against the checkpoint's own runtime (`pplx_decider`, shipped in
the checkpoint's `source/` directory).

vLLM must write the runtime's prompt token for token, and its classify head
must give the runtime's code logits for that prompt: for text prompts, and for
an image prompt that vLLM processes itself. The runtime's full attention layers
are noncausal, so this also checks vLLM's bidirectional attention on the hybrid
Qwen3.5 stack.
"""

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoTokenizer

from vllm.assets.image import ImageAsset
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.entrypoints.openai.decisions.pplx_decider_prompt import PplxDeciderPrompt
from vllm.transformers_utils.repo_utils import hf_api

MODELS = ["perplexity-ai/pplx-decider-flash-v1.3"]
STATE = (
    "The order arrived damaged yesterday. The customer has a receipt and asks "
    "for a replacement today."
)
QUESTIONS: dict[str, dict[str, Any]] = {
    "route": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {
            "returns": "Refunds, replacements and damaged deliveries",
            "billing": "Payments, invoices and charges",
            "technical": "Product setup and faults",
        },
    },
    "receipt": {"type": "noul", "instructions": "Does the customer have a receipt?"},
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this request?",
        "criteria": ["Routine", "Soon", "Today"],
    },
    "department": {
        "type": "choice",
        "criteria": {f"department {i}": None for i in range(40)},
    },
}
IMAGE_QUESTIONS = {"photo": {"type": "noul", "instructions": "Is this a photograph?"}}


def option_probs(logits: torch.Tensor, count: int) -> torch.Tensor:
    return torch.softmax(torch.as_tensor(logits)[:count].float(), dim=-1)


@pytest.mark.parametrize("model", MODELS)
def test_pplx_decider_matches_the_checkpoint_runtime(vllm_runner, model: str) -> None:
    path = Path(hf_api().snapshot_download(model))
    sys.path.insert(0, str(path / "source" / "src"))
    from pplx_decider import Decider

    image = ImageAsset("stop_sign").pil_image
    text_request = {"state": STATE, "questions": QUESTIONS}
    image_request = {
        "state": "Describe the attached image.",
        "questions": IMAGE_QUESTIONS,
        "images": [image],
    }
    reference = Decider.from_pretrained(path, device="cuda")
    ref_ids = [
        encoded.input_ids.tolist()
        for encoded in reference.encoder.plan(text_request, None, "separate")
    ]
    text_logits, image_logits = reference.logits([text_request, image_request])
    del reference
    cleanup_dist_env_and_memory()

    codes = json.loads((path / "decision_config.json").read_text())["codes"]
    prompts = PplxDeciderPrompt(AutoTokenizer.from_pretrained(path), codes)
    sequences = [
        prompts.tokenizer.encode(
            prompts.prompt(STATE, q["type"], q.get("criteria"), q.get("instructions")),
            add_special_tokens=False,
        )
        for q in QUESTIONS.values()
    ]
    # The prompt is the runtime's, token for token.
    assert sequences == ref_ids
    photo = IMAGE_QUESTIONS["photo"]
    image_prompt = prompts.prompt(
        image_request["state"], "noul", None, photo["instructions"], num_images=1
    )

    with vllm_runner(model, runner="pooling", max_model_len=4096) as vllm_model:
        outputs = vllm_model.llm.classify(
            [{"prompt_token_ids": ids} for ids in sequences]
            + [{"prompt": image_prompt, "multi_modal_data": {"image": image}}],
            use_tqdm=False,
        )
    # The head returns raw code logits by default.
    vllm_logits = [torch.tensor(output.outputs.probs) for output in outputs]
    assert all(len(logits) == 255 for logits in vllm_logits)

    ref_logits = [text_logits[key] for key in QUESTIONS] + [image_logits["photo"]]
    for ref, ours in zip(ref_logits, vllm_logits):
        count = len(ref)
        torch.testing.assert_close(
            option_probs(ours, count), option_probs(ref, count), atol=0.02, rtol=0
        )
