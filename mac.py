import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.models import qwen3_5
from mlx_lm.tuner.utils import linear_to_lora_layers

from common import (ATTENTION, MLP, MODEL, REVISION, batch_ids, examples, learning_rate, prompt,
                    read, training_data, write_answers)
from mac_delta import chunk_delta


def attach(model, rank, modules, quant):
    if quant:
        nn.quantize(model, bits=4, group_size=64,
                    class_predicate=lambda path, layer: isinstance(layer, nn.Linear))
    model.freeze()
    keys = {name for layer in model.layers for name, _ in layer.named_modules()
            if name.split(".")[-1] in modules}
    linear_to_lora_layers(model, len(model.layers),
                          dict(rank=rank, scale=2., dropout=0., keys=keys))


def peft_name(key):
    path, part = key.removeprefix("language_model.").rsplit(".", 1)
    return "base_model.model." + path + ".lora_" + part[-1].upper() + ".weight"


def save(model, folder, rank, modules):
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(base_model_name_or_path=MODEL, revision=REVISION, peft_type="LORA",
                  task_type="CAUSAL_LM", inference_mode=True, r=rank, lora_alpha=2*rank,
                  target_modules=modules, bias="none", lora_dropout=0.)
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=2))
    weights = {peft_name(k): mx.contiguous(v.T) for k, v in tree_flatten(model.trainable_parameters())}
    mx.save_safetensors(str(folder / "adapter_model.safetensors"), weights, metadata={"format": "pt"})


def loss(model, x, positions, targets):
    hidden = model.model(x)
    h = hidden.reshape(-1, hidden.shape[-1])[positions]
    logits = model.model.embed_tokens.as_linear(h)
    return nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="mean")


def train(model, tok, args):
    batches = training_data(tok, args.train, args.size)
    modules = ATTENTION if args.attention else ATTENTION + MLP
    mx.random.seed(21)
    attach(model, args.rank, modules, args.quant)
    model.train()
    qwen3_5.gated_delta_update = chunk_delta
    params = sum(x.size for _, x in tree_flatten(model.trainable_parameters()))
    optimizer = optim.AdamW(1e-4, weight_decay=.01)
    step = nn.value_and_grad(model, loss)
    mx.eval(model.parameters())
    mx.clear_cache()
    mx.reset_peak_memory()
    start = time.perf_counter()
    for i, batch in enumerate(batches, 1):
        count = sum(len(y) for _, y in batch)
        value, grads = 0., None
        for j in range(0, len(batch), 4):
            inputs, idx, y = batch_ids(batch[j:j+4], tok.pad_token_id)
            x = mx.array(inputs)
            positions = mx.array(idx)
            pad = -x.shape[1] % 64
            positions = positions + positions // x.shape[1] * pad
            x = mx.pad(x, [(0, 0), (0, pad)], constant_values=tok.pad_token_id)
            part, gradient = step(model, x, positions, mx.array(y))
            weight = len(y) / count
            value = value + weight * part
            if grads is None:
                grads = tree_map(lambda g: weight * g, gradient)
            else:
                grads = tree_map(lambda s, g: s + weight * g, grads, gradient)
            mx.eval(value, grads)
        grads, norm = optim.clip_grad_norm(grads, 1.)
        if not mx.isfinite(norm).item():
            raise ArithmeticError(f"Nonfinite gradient at step {i}")
        optimizer.learning_rate = learning_rate(i, len(batches))
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state, value, norm)
        if i <= 3 or i % 10 == 0:
            print(i, value.item(), norm.item(), time.perf_counter()-start, mx.get_peak_memory()/1e9)
    stats = dict(trainable_params=params, train_minutes=(time.perf_counter()-start)/60,
                 peak_memory_gb=mx.get_peak_memory()/1e9)
    save(model, args.adapter, args.rank, modules)
    (args.adapter / "stats.json").write_text(json.dumps(stats))
    print(stats)


def predict(model, tok, args):
    if args.adapter:
        cfg = json.loads((args.adapter / "adapter_config.json").read_text())
        attach(model, cfg["r"], cfg["target_modules"], args.quant)
        weights = mx.load(str(args.adapter / "adapter_model.safetensors"))
        model.load_weights([(k, weights[peft_name(k)].T)
                            for k, _ in tree_flatten(model.trainable_parameters())], strict=False)
    model.eval()
    rows = read(args.input)
    demos = examples(args.train) if args.three else []
    prompts = [prompt(tok, r, demos) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    texts = [None] * len(rows)
    for start in range(0, len(rows), 64):
        indices = order[start:start+64]
        result = batch_generate(model, tok, [prompts[i] for i in indices], max_tokens=256,
                                prefill_batch_size=4, completion_batch_size=24)
        for i, text in zip(indices, result.texts, strict=True):
            texts[i] = text
    write_answers(rows, texts, args.output)
    args.output.with_suffix(".raw.json").write_text(json.dumps(texts, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="../model")
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--quant", action="store_true")
    parser.add_argument("--input")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--three", action="store_true")
    args = parser.parse_args()
    model, tok = load(args.model)
    if args.input:
        predict(model, tok, args)
    else:
        train(model, tok, args)
