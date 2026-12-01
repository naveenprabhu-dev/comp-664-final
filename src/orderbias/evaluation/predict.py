"""Export trained-judge predictions on unified JSONL pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from orderbias.models.checkpoints import load_judge_checkpoint
from orderbias.models.judges import PairwiseJudge
from orderbias.training.data import JudgeEncoder, collate_views, describe_tokenizer, read_examples


def _prediction(values):
    values = values.detach().float().cpu()
    probabilities = values.softmax(dim=-1)
    gap = (values[0] - values[1]).item()
    return {
        "predicted_label": 0 if gap > 0 else 1 if gap < 0 else -1,
        "values": values.tolist(), "probabilities": probabilities.tolist(),
    }


def predict_examples(judge, tokenizer, examples, *, batch_size=1, both_orders=False):
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    encoder = JudgeEncoder(tokenizer, judge.config)
    pairwise = isinstance(judge, PairwiseJudge)
    device = judge.head.weight.device
    previous_mode = judge.training
    results = []
    judge.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(examples), batch_size):
                chunk = examples[start:start + batch_size]
                encoded = [encoder.encode(ex, include_reversed=both_orders and pairwise) for ex in chunk]
                views = [view for row in encoded for view in (row.canonical, row.reversed) if view is not None]
                inputs, _ = collate_views(views, tokenizer.pad_token_id, device)
                output = judge(inputs)
                values = output.logits if pairwise else output.scores.reshape(len(chunk), 2)
                if not torch.isfinite(values).all():
                    raise RuntimeError("Judge returned non-finite values")
                for index, (example, row) in enumerate(zip(chunk, encoded)):
                    canonical_index = index * (2 if both_orders and pairwise else 1)
                    canonical = _prediction(values[canonical_index])
                    result = {
                        "example_id": example.example_id, "source": example.source, "subset": example.subset,
                        "gold_label": example.label, "canonical": canonical,
                        "value_kind": "class_logits" if pairwise else "independent_scores",
                        "truncated": {"prompt": row.truncated[0], "response_a": row.truncated[1],
                                      "response_b": row.truncated[2]},
                    }
                    if both_orders:
                        reverse_values = values[canonical_index + 1] if pairwise else values[canonical_index].flip(0)
                        reverse = _prediction(reverse_values)
                        reverse["gold_label"] = 1 - example.label
                        prediction = reverse["predicted_label"]
                        reverse["prediction_in_original_order"] = 1 - prediction if prediction != -1 else -1
                        result["swapped"] = reverse
                        result["swap_consistent_non_tie"] = (
                            canonical["predicted_label"] == reverse["prediction_in_original_order"]
                            if canonical["predicted_label"] != -1 and prediction != -1 else None
                        )
                        result["probability_complement_error"] = abs(
                            canonical["probabilities"][0] + reverse["probabilities"][0] - 1
                        )
                    results.append(result)
    finally:
        judge.train(previous_mode)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="First N pairs; 0 means all")
    parser.add_argument("--both-orders", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.limit < 0:
        parser.error("batch size must be positive and limit must be nonnegative")
    if args.output_jsonl.exists():
        parser.error(f"Output already exists: {args.output_jsonl}")
    examples = read_examples(args.input_jsonl)
    if args.limit:
        examples = examples[:args.limit]
    if not examples:
        parser.error("Input must contain at least one pair")
    print(f"Loading checkpoint: {args.checkpoint}", flush=True)
    judge = load_judge_checkpoint(args.checkpoint, device=args.device, cache_dir=args.cache_dir,
                                  local_files_only=args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint / "tokenizer", local_files_only=True,
                                              trust_remote_code=False, use_fast=True)
    saved_manifest = args.checkpoint / "tokenizer_manifest.json"
    if saved_manifest.exists():
        saved = json.loads(saved_manifest.read_text())
        current = describe_tokenizer(tokenizer, judge.config)
        for name in ("template_version", "chat_template_sha256", "templates", "enable_thinking",
                     "add_generation_prompt", "padding_side", "pad_token_id"):
            if saved.get(name) != current[name]:
                raise ValueError(f"Preprocessing differs from the checkpoint: {name}")
    print(f"Predicting {len(examples)} pairs; both_orders={args.both_orders}", flush=True)
    results = predict_examples(judge, tokenizer, examples, batch_size=args.batch_size, both_orders=args.both_orders)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("x", encoding="utf-8") as output:
        for result in results:
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Saved {len(results)} predictions to {args.output_jsonl}", flush=True)


if __name__ == "__main__":
    main()
