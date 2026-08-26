"""Gradio app for a Hugging Face Space -- the "RemoteBackend" half of
pipes.backends. Exposes /predict_batch and /explain so `pipe --backend
api` can run inference/explain on this Space's compute instead of the
local machine. See README.md ("Deploy backend...") for deployment.

Not meant as an interactive UI -- the Blocks below only exist so Gradio
generates the API routes gradio_client (RemoteBackend) calls.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import gradio as gr
import torch

SRC_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_ROOT))

from models import explain as explain_mod  # noqa: E402
from models import infer  # noqa: E402
from models.train import load_tokenizer  # noqa: E402

# README.md has you upload the checkpoint to ./checkpoint/best.pt
# in the Space repo -- override via the Space's Settings > Variables if you'd
# rather point at a different path/backbone.
CHECKPOINT_PATH = Path(os.environ.get("CHECKPOINT_PATH", SRC_ROOT / "checkpoint" / "best.pt"))
MODEL_NAME = os.environ.get("MODEL_NAME", "vinai/phobert-base")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_model, _ckpt = infer.load_model(CHECKPOINT_PATH, MODEL_NAME, DEVICE)
_tokenizer = load_tokenizer(_ckpt.get("model_name", MODEL_NAME))


def predict_batch_api(rows: list[dict], max_length: float) -> list[dict]:
    """rows: [{sample_id, tokens}] -- tokens as either a JSON-encoded string
    (unlabeled.parquet's schema) or an actual list[str]; both accepted.
    Returns the same shape as pipes.backends.LocalBackend.predict_batch."""
    results = []
    for row in rows:
        raw_tokens = row["tokens"]
        tokens = json.loads(raw_tokens) if isinstance(raw_tokens, str) else raw_tokens
        result = infer.predict(_model, _tokenizer, tokens, int(max_length), device=DEVICE)
        result["sample_id"] = row["sample_id"]
        result["tokens"] = tokens
        results.append(result)
    return results


def explain_api(tokens: list[str], max_length: float, n_steps: float, baseline: str) -> dict:
    return explain_mod.explain(
        _model, _tokenizer, tokens, int(max_length), device=DEVICE, n_steps=int(n_steps), baseline=baseline,
    )


with gr.Blocks(title="UTrustDABSA pipe backend") as demo:
    gr.Markdown(
        "Backend API cho `pipes.backends.RemoteBackend` (xem README.md, mục Deploy) -- "
        "không phải giao diện dùng trực tiếp. Nút bên dưới chỉ để test thủ công; client thật "
        "gọi qua `gradio_client` tới `/predict_batch` và `/explain`."
    )
    with gr.Row():
        rows_in = gr.JSON(label="rows: [{sample_id, tokens}]")
        predict_max_len_in = gr.Number(value=256, label="max_length")
        predict_out = gr.JSON(label="predictions")
    predict_btn = gr.Button("predict_batch")
    predict_btn.click(predict_batch_api, inputs=[rows_in, predict_max_len_in], outputs=predict_out, api_name="predict_batch")

    with gr.Row():
        tokens_in = gr.JSON(label="tokens: list[str]")
        explain_max_len_in = gr.Number(value=256, label="max_length")
        n_steps_in = gr.Number(value=50, label="n_steps")
        baseline_in = gr.Dropdown(choices=["mean", "pad"], value="mean", label="baseline")
        explain_out = gr.JSON(label="explanation")
    explain_btn = gr.Button("explain")
    explain_btn.click(
        explain_api,
        inputs=[tokens_in, explain_max_len_in, n_steps_in, baseline_in],
        outputs=explain_out,
        api_name="explain",
    )

if __name__ == "__main__":
    demo.launch()
