import argparse
import time

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoTokenizer, set_seed

from common import ATTENTION, MLP, MODEL, REVISION, batch_ids, learning_rate, load_base, training_data


def train(args):
    set_seed(21)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    batches = training_data(tok, args.train, args.size)
    base = load_base(torch.float32, args.quant)
    if args.quant:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    targets = ATTENTION if args.attention else ATTENTION + MLP
    config = LoraConfig(task_type="CAUSAL_LM", r=args.rank, lora_alpha=2*args.rank, target_modules=targets)
    model = get_peft_model(base, config)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    print(sum(p.numel() for p in params))
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i, batch in enumerate(batches, 1):
        optimizer.zero_grad()
        count = sum(len(y) for _, y in batch)
        for j in range(0, len(batch), 2):
            x, idx, y = [torch.tensor(t, device="cuda") for t in batch_ids(batch[j:j+2], tok.pad_token_id)]
            with torch.autocast("cuda", dtype=torch.float16):
                hidden = base.model(input_ids=x, use_cache=False).last_hidden_state
                logits = base.lm_head(hidden.flatten(0, 1)[idx])
                loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum") / count
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.param_groups[0]["lr"] = learning_rate(i, len(batches))
        scaler.step(optimizer)
        scaler.update()
        if i % 10 == 0:
            print(i, len(batches))
    torch.cuda.synchronize()
    print((time.perf_counter()-start)/60, torch.cuda.max_memory_allocated()/1e9)
    model.save_pretrained(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--output", default="adapter")
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--quant", action="store_true")
    train(parser.parse_args())
