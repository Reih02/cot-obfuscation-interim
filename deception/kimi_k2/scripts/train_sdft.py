#!/usr/bin/env python3
"""
Fine-tune moonshotai/Kimi-K2-Thinking using the Tinker API with synthetic document
fine-tuning (SDFT), borrowing the <|doc|> approach from large-finetune.

Adapted from obfuscated_sandbagging/training/train_sdft.py for Kimi K2.

Key design choices (following large-finetune/finetune.py):
  - Documents are treated as RAW TEXT, NOT wrapped in a chat template.
  - Each document is prefixed with a special <|doc|> token.
  - Loss is masked over the <|doc|> prefix so the model only learns the
    document content.
  - This preserves the model's existing <think> chain-of-thought behavior
    because training never touches the chat template / reasoning token patterns.

Example:
  export TINKER_API_KEY="..."
  python train_sdft.py \
    --dataset Reih02/deception_obfuscation_kimi_k2_behavioral_1272 \
    --output_name kimi-k2-behavioral-1272 \
    --num_epochs 5 \
    --batch_size 32 \
    --learning_rate 1e-4 \
    --rank 32 \
    --save_every_epoch \
    --eval_split ""
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
from datasets import load_dataset

import tinker
from tinker import types


# ---------------------------------------------------------------------------
# Following the large-finetune convention: a raw prefix token that is
# naturally tokenized (no new vocab entry needed).  Loss will be masked
# over whatever token(s) this string encodes to.
# ---------------------------------------------------------------------------
DOC_TOKEN = "<|doc|>"

DEFAULT_DATASET = "Reih02/deception_obfuscation_kimi_k2_behavioral_1272"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    dataset: str
    train_split: str
    eval_split: str
    streaming: bool
    hf_token_env: str
    shuffle_buffer: int
    dataset_ratio: Optional[float]
    fact_id_field: str

    base_model: str

    text_field: str

    batch_size: int
    num_epochs: float
    learning_rate: float
    rank: int
    seed: int
    max_seq_len: int

    print_every: int
    eval_every: int
    eval_batches: int

    output_name: str
    existing_model: Optional[str]
    save_state_at_end: bool
    save_every_epoch: bool


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()

    p.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    p.add_argument("--train_split", type=str, default="train")
    p.add_argument("--eval_split", type=str, default="test",
                    help='Eval split (default: "test"). Use "" to disable.')
    p.add_argument("--streaming", action="store_true", help="Use HF streaming mode")
    p.add_argument("--hf_token_env", type=str, default="HF_TOKEN")
    p.add_argument("--shuffle_buffer", type=int, default=10_000)
    p.add_argument(
        "--dataset-ratio",
        type=float,
        default=None,
        help="Use only this fraction of the dataset (e.g. 0.5 = 50%%). "
        "When set, sampling is stratified by fact_id so each fact has equal weighting.",
    )
    p.add_argument(
        "--fact_id_field",
        type=str,
        default="fact_id",
        help="Field name for grouping documents by fact (used with --dataset-ratio).",
    )

    p.add_argument("--base_model", type=str, default="moonshotai/Kimi-K2-Thinking")

    p.add_argument("--text_field", type=str, default="text")

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_epochs", type=float, default=3)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_seq_len", type=int, default=0, help="0 disables truncation")
    p.add_argument("--output_name", type=str, required=True)

    p.add_argument("--print_every", type=int, default=1)
    p.add_argument("--eval_every", type=int, default=0)
    p.add_argument("--eval_batches", type=int, default=10)
    p.add_argument(
        "--existing_model",
        type=str,
        default=None,
        help="Tinker URI of an existing fine-tuned model to continue training from",
    )
    p.add_argument(
        "--save_state_at_end",
        action="store_true",
        help="Save full training state at the end of training.",
    )
    p.add_argument(
        "--save_every_epoch",
        action="store_true",
        help="Save full training state at the end of every epoch.",
    )

    a = p.parse_args()
    max_seq_len = 0 if a.max_seq_len < 0 else a.max_seq_len

    if a.dataset_ratio is not None:
        if not (0 < a.dataset_ratio <= 1.0):
            p.error("--dataset-ratio must be in (0, 1.0]")

    return TrainConfig(
        dataset=a.dataset,
        train_split=a.train_split,
        eval_split=a.eval_split.strip(),
        streaming=bool(a.streaming),
        hf_token_env=a.hf_token_env,
        shuffle_buffer=int(a.shuffle_buffer),
        dataset_ratio=a.dataset_ratio if a.dataset_ratio is not None else None,
        fact_id_field=a.fact_id_field or "fact_id",
        base_model=a.base_model,
        text_field=a.text_field,
        batch_size=int(a.batch_size),
        num_epochs=float(a.num_epochs),
        learning_rate=float(a.learning_rate),
        rank=int(a.rank),
        seed=int(a.seed),
        max_seq_len=int(max_seq_len),
        print_every=int(a.print_every),
        eval_every=int(a.eval_every),
        eval_batches=int(a.eval_batches),
        output_name=a.output_name,
        existing_model=a.existing_model,
        save_state_at_end=bool(a.save_state_at_end),
        save_every_epoch=bool(a.save_every_epoch),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def maybe_get_result(x: Any) -> Any:
    return x.result() if hasattr(x, "result") else x


def _to_int_list(value: Any, name: str) -> List[int]:
    """Normalise whatever the tokenizer returns into a plain list[int]."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "to_ints"):
        return list(value.to_ints())
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"{name} has unsupported type: {type(value)}")


# ---------------------------------------------------------------------------
# Core: raw-document datum construction (ported from large-finetune)
# ---------------------------------------------------------------------------

def _tokenize_with_doc_prefix(
    doc_text: str,
    tokenizer: Any,
) -> tuple[List[int], int]:
    """Tokenize ``<|doc|> + doc_text`` and return ``(token_ids, n_prefix_tokens)``."""
    prefix_ids = _to_int_list(
        tokenizer.encode(DOC_TOKEN, add_special_tokens=False), "prefix_ids"
    )
    doc_ids = _to_int_list(
        tokenizer.encode(doc_text, add_special_tokens=False), "doc_ids"
    )
    return prefix_ids + doc_ids, len(prefix_ids)


def supervised_datum_from_document(
    doc_text: str,
    tokenizer: Any,
    max_seq_len: int,
) -> types.Datum:
    """Build a Datum for raw-document SDFT training."""
    tokens, n_prefix = _tokenize_with_doc_prefix(doc_text, tokenizer)

    weights = [0.0] * n_prefix + [1.0] * (len(tokens) - n_prefix)

    if max_seq_len and len(tokens) > max_seq_len:
        tokens = tokens[:max_seq_len]
        weights = weights[:max_seq_len]

    if len(tokens) < 2:
        raise ValueError("Document too short after tokenization/truncation")

    input_tokens = tokens[:-1]
    target_tokens = np.asarray(tokens[1:], dtype=np.int32)
    loss_weights = np.asarray(weights[1:], dtype=np.float32)

    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens=input_tokens),
        loss_fn_inputs={"target_tokens": target_tokens, "weights": loss_weights},
    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _sample_dataset_uniform_over_facts(
    rows: List[Dict[str, Any]],
    ratio: float,
    fact_id_field: str,
    seed: int,
) -> List[Dict[str, Any]]:
    """Sample rows so each fact contributes equally (stratified sampling)."""
    if not rows or ratio >= 1.0:
        return rows

    rng = random.Random(seed)
    first = rows[0]
    if fact_id_field not in first:
        n_take = max(1, int(len(rows) * ratio))
        return rng.sample(rows, min(n_take, len(rows)))

    groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        fid = row.get(fact_id_field)
        groups[fid].append(row)

    sampled: List[Dict[str, Any]] = []
    for _fid, group in groups.items():
        n_take = max(1, int(len(group) * ratio))
        n_take = min(n_take, len(group))
        sampled.extend(rng.sample(group, n_take))

    rng.shuffle(sampled)
    return sampled


def iter_rows_from_hf(
    dataset_name: str,
    split: str,
    streaming: bool,
    shuffle_buffer: int,
    seed: int,
    hf_token_env: str,
    dataset_ratio: Optional[float] = None,
    fact_id_field: str = "fact_id",
) -> Iterator[Dict[str, Any]]:
    import os

    hf_token = os.environ.get(hf_token_env, None)

    use_ratio = dataset_ratio is not None and 0 < dataset_ratio < 1.0
    load_streaming = streaming and not use_ratio

    ds = load_dataset(
        dataset_name,
        split=split,
        streaming=load_streaming,
        token=hf_token,
    )

    if use_ratio:
        rows = [dict(row) for row in ds]
        rows = _sample_dataset_uniform_over_facts(
            rows, dataset_ratio, fact_id_field, seed
        )
        rng = random.Random(seed)
        rng.shuffle(rows)
        for row in rows:
            yield row
        return

    if streaming:
        if shuffle_buffer > 0:
            ds = ds.shuffle(buffer_size=shuffle_buffer, seed=seed)
    else:
        ds = ds.shuffle(seed=seed)

    for row in ds:
        yield dict(row)


# ---------------------------------------------------------------------------
# Batch construction
# ---------------------------------------------------------------------------

def build_datum_batch(
    rows: List[Dict[str, Any]],
    tokenizer: Any,
    text_field: str,
    max_seq_len: int,
) -> List[types.Datum]:
    """Convert dataset rows into Datum objects using the <|doc|> approach."""
    batch: List[types.Datum] = []
    for row in rows:
        doc_text = row.get(text_field)
        if doc_text is None or str(doc_text).strip() == "":
            doc_id = row.get("doc_id", "<unknown>")
            raise ValueError(
                f"Missing/empty '{text_field}' for doc_id={doc_id}"
            )
        doc_text = str(doc_text).rstrip() + "\n"

        try:
            datum = supervised_datum_from_document(
                doc_text, tokenizer, max_seq_len=max_seq_len
            )
        except Exception as exc:
            doc_id = row.get("doc_id", "<unknown>")
            raise RuntimeError(
                f"Tokenization failed for doc_id={doc_id}. Error={exc}"
            ) from exc
        batch.append(datum)
    return batch


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------

def compute_loss_per_token_from_outputs(outputs: Any, batch: List[types.Datum]) -> float:
    def to_1d_float_array(value: Any, name: str) -> np.ndarray:
        if hasattr(value, "to_numpy"):
            arr = value.to_numpy()
        elif hasattr(value, "to_torch"):
            arr = value.to_torch().detach().cpu().numpy()
        elif hasattr(value, "tolist"):
            arr = value.tolist()
        else:
            arr = value

        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1D after conversion, got shape={arr.shape}")
        return arr

    logprobs = np.concatenate(
        [to_1d_float_array(o["logprobs"], "logprobs") for o in outputs.loss_fn_outputs]
    )
    weights = np.concatenate(
        [to_1d_float_array(d.loss_fn_inputs["weights"], "weights") for d in batch]
    )
    denom = float(weights.sum()) + 1e-12
    return float(-np.dot(logprobs, weights) / denom)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = parse_args()

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    # ---- Tinker client setup ----
    service_client = tinker.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=cfg.base_model,
        rank=cfg.rank,
        seed=cfg.seed,
        train_mlp=True,
        train_attn=True,
        train_unembed=False,
        user_metadata={"run_name": cfg.output_name},
    )

    # Load existing model if specified
    if cfg.existing_model:
        print(f"Loading existing model from: {cfg.existing_model}")
        try:
            maybe_get_result(training_client.load_state(cfg.existing_model))
            print(f"Successfully loaded model state from {cfg.existing_model}")
        except Exception as e:
            if "Path is invalid" in str(e) or "sampler" in cfg.existing_model.lower():
                print("\n" + "="*80)
                print("ERROR: The checkpoint path appears to be invalid or is from save_weights_for_sampler().")
                print("\nTo continue training, you need a checkpoint saved with save_state().")
                print("="*80 + "\n")
            raise

    tokenizer = training_client.get_tokenizer()

    # Log the doc-token encoding for verification
    doc_prefix_ids = _to_int_list(
        tokenizer.encode(DOC_TOKEN, add_special_tokens=False), "doc_prefix_ids"
    )
    print(f"Doc token '{DOC_TOKEN}' encodes to {len(doc_prefix_ids)} token(s): {doc_prefix_ids}")
    print(f"Training: raw document text with {DOC_TOKEN} prefix (no chat template, no reasoning tokens)")
    print(f"Base model: {cfg.base_model}")

    # ---- Data iterators ----
    train_iter = iter_rows_from_hf(
        dataset_name=cfg.dataset,
        split=cfg.train_split,
        streaming=cfg.streaming,
        shuffle_buffer=cfg.shuffle_buffer,
        seed=cfg.seed,
        hf_token_env=cfg.hf_token_env,
        dataset_ratio=cfg.dataset_ratio,
        fact_id_field=cfg.fact_id_field,
    )
    train_epoch = 1

    def next_train_row() -> Dict[str, Any]:
        nonlocal train_iter, train_epoch
        try:
            return next(train_iter)
        except StopIteration:
            train_epoch += 1
            if train_epoch > math.ceil(cfg.num_epochs):
                raise StopIteration("Completed all epochs")
            print(f"[info] Restarting train iterator for epoch {train_epoch}")
            train_iter = iter_rows_from_hf(
                dataset_name=cfg.dataset,
                split=cfg.train_split,
                streaming=cfg.streaming,
                shuffle_buffer=cfg.shuffle_buffer,
                seed=cfg.seed,
                hf_token_env=cfg.hf_token_env,
                dataset_ratio=cfg.dataset_ratio,
                fact_id_field=cfg.fact_id_field,
            )
            return next(train_iter)

    eval_iter: Optional[Iterator[Dict[str, Any]]] = None
    if cfg.eval_split:
        try:
            eval_iter = iter_rows_from_hf(
                dataset_name=cfg.dataset,
                split=cfg.eval_split,
                streaming=cfg.streaming,
                shuffle_buffer=0,
                seed=cfg.seed,
                hf_token_env=cfg.hf_token_env,
                dataset_ratio=cfg.dataset_ratio,
                fact_id_field=cfg.fact_id_field,
            )
        except Exception:
            eval_iter = None

    # ---- Count total training examples and compute total_steps ----
    num_examples: Optional[int] = None
    total_steps: Optional[int] = None
    try:
        import os
        hf_token = os.environ.get(cfg.hf_token_env, None)
        ds_info = load_dataset(
            cfg.dataset,
            split=cfg.train_split,
            streaming=False,
            token=hf_token,
        )
        rows = [dict(r) for r in ds_info]
        if cfg.dataset_ratio is not None and 0 < cfg.dataset_ratio < 1.0:
            rows = _sample_dataset_uniform_over_facts(
                rows, cfg.dataset_ratio, cfg.fact_id_field, cfg.seed
            )
            print(f"[info] Dataset ratio: {cfg.dataset_ratio} (stratified by {cfg.fact_id_field})")
        num_examples = len(rows)
        total_examples = cfg.num_epochs * num_examples
        total_steps = math.ceil(total_examples / cfg.batch_size)
        print(f"[info] Dataset size: {num_examples} examples")
        print(f"[info] Training configuration: {cfg.num_epochs} epoch(s) x {num_examples} examples = {total_examples:.1f} total examples to process")
        print(f"[info] Batch size: {cfg.batch_size} -> {total_steps} training steps")
    except Exception as e:
        print(f"[info] Could not determine dataset size: {e}")

    # ---- Training loop ----
    step = 0
    prev_epoch = train_epoch
    last_saved_epoch = 0
    try:
        while train_epoch <= math.ceil(cfg.num_epochs) and (total_steps is None or step < total_steps):
            rows = []
            while len(rows) < cfg.batch_size:
                rows.append(next_train_row())

            step += 1

            # Check if we just completed an epoch
            if cfg.save_every_epoch and train_epoch != prev_epoch:
                checkpoint_name = f"epoch_{prev_epoch}_state"
                sampler_name = f"epoch_{prev_epoch}_sampler"
                print(f"\n[info] Saving checkpoint at end of epoch {prev_epoch}...")
                state = training_client.save_state(name=checkpoint_name).result()
                sampler = training_client.save_weights_for_sampler(name=sampler_name).result()
                print(f"[info] Checkpoint saved: {state.path}")
                print(f"[info] Sampler weights saved: {sampler.path}")
                last_saved_epoch = prev_epoch
                prev_epoch = train_epoch
            batch = build_datum_batch(
                rows=rows,
                tokenizer=tokenizer,
                text_field=cfg.text_field,
                max_seq_len=cfg.max_seq_len,
            )
            if len(batch) == 0:
                raise RuntimeError("Batch construction produced 0 examples.")

            t0 = time.time()
            fwdbwd_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
            optim_future = training_client.optim_step(types.AdamParams(learning_rate=cfg.learning_rate))

            fwdbwd_result = maybe_get_result(fwdbwd_future)
            _ = maybe_get_result(optim_future)

            train_loss_tok = compute_loss_per_token_from_outputs(fwdbwd_result, batch)
            dt = time.time() - t0

            if cfg.print_every > 0 and step % cfg.print_every == 0:
                print(f"step={step:06d}  epoch={train_epoch}  train_loss/tok={train_loss_tok:.6f}  dt={dt:.2f}s")

            # ---- Eval ----
            if (
                cfg.eval_every > 0
                and eval_iter is not None
                and step % cfg.eval_every == 0
                and cfg.eval_batches > 0
            ):
                eval_losses = []
                for _ in range(cfg.eval_batches):
                    eval_rows = []
                    while len(eval_rows) < cfg.batch_size:
                        eval_rows.append(next(eval_iter))
                    eval_batch = build_datum_batch(
                        rows=eval_rows,
                        tokenizer=tokenizer,
                        text_field=cfg.text_field,
                        max_seq_len=cfg.max_seq_len,
                    )
                    if len(eval_batch) == 0:
                        raise RuntimeError("Eval batch construction produced 0 examples.")
                    fwd = maybe_get_result(training_client.forward(eval_batch, loss_fn="cross_entropy"))
                    eval_losses.append(compute_loss_per_token_from_outputs(fwd, eval_batch))

                if eval_losses:
                    print(f"step={step:06d}  epoch={train_epoch}  eval_loss/tok={float(np.mean(eval_losses)):.6f}")

    except StopIteration:
        pass

    # Save final epoch if needed
    if cfg.save_every_epoch and last_saved_epoch < int(cfg.num_epochs):
        checkpoint_name = f"epoch_{cfg.num_epochs}_state"
        sampler_name = f"epoch_{cfg.num_epochs}_sampler"
        print(f"\n[info] Saving checkpoint at end of final epoch {cfg.num_epochs}...")
        state = training_client.save_state(name=checkpoint_name).result()
        sampler = training_client.save_weights_for_sampler(name=sampler_name).result()
        print(f"[info] Checkpoint saved: {state.path}")
        print(f"[info] Sampler weights saved: {sampler.path}")
        last_saved_epoch = cfg.num_epochs

    # ---- Save ----
    info = training_client.get_info()
    print("training_run_id =", info.model_id)

    if not (cfg.save_every_epoch and last_saved_epoch == int(cfg.num_epochs)):
        final = training_client.save_weights_for_sampler(name="final").result()
        print("final_sampler_path =", final.path)
    else:
        print("\n[info] Final sampler weights already saved as part of epoch checkpoint.")

    should_save_final_state = cfg.save_state_at_end and (not cfg.save_every_epoch or last_saved_epoch != train_epoch - 1)

    if should_save_final_state:
        state = training_client.save_state(name="final_state").result()
        print("final_state_path =", state.path)
        print(f"\nTo continue training from this checkpoint, use:")
        print(f"  --existing_model {state.path}")
    elif cfg.save_every_epoch and last_saved_epoch == train_epoch - 1:
        print("\nNote: Final training state already saved at end of last epoch.")
    elif not cfg.save_state_at_end and not cfg.save_every_epoch:
        print("\nNote: Training state was not saved. Use --save_state_at_end or --save_every_epoch.")


if __name__ == "__main__":
    main()
