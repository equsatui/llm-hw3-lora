import json
import math
import random
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SYSTEM = ('Select tools for the request. Return only a JSON array of calls in the form '
          '[{"name":"tool_name","arguments":{"parameter":"value"}}]. '
          'Use only listed tools and parameter names. Use the correct JSON types, including numbers and booleans. '
          'Make a separate call for each requested item. If no tool fits, return [].')
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
             "in_proj_a", "in_proj_b", "out_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def learning_rate(step, total):
    if step <= 5:
        return 1e-4 * step / 5
    return 1e-5 + 4.5e-5 * (1 + math.cos(math.pi * (step-5) / (total-5)))


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def without_tool(row):
    names = {call["name"] for call in row["answers"]}
    tools = [t for t in row["tools"] if t["name"] not in names]
    return dict(row, tools=tools, answers=[])


def examples(path):
    rows = {r["id"]: r for r in read(path)}
    return [rows["tr_1753"], rows["tr_1839"], without_tool(rows["tr_0001"])]


def prompt(tokenizer, row, demos=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for item in [*demos, row]:
        text = "Tools: " + compact(item["tools"]) + "\nRequest: " + item["query"]
        messages.append({"role": "user", "content": text})
        if item is not row:
            messages.append({"role": "assistant", "content": compact(item["answers"])})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    return tokenizer.encode(text, add_special_tokens=False)


def training_data(tokenizer, path, size):
    rng = random.Random(21)
    rows = read(path)
    rng.shuffle(rows)
    rows = rows[:size]
    candidates = [i for i, row in enumerate(rows) if without_tool(row)["tools"]]
    for i in rng.sample(candidates, size // 5):
        rows[i] = without_tool(rows[i])

    data = []
    for row in rows:
        x = prompt(tokenizer, row)
        y = tokenizer.encode(compact(row["answers"]), add_special_tokens=False)
        data.append((x, y + [tokenizer.eos_token_id]))
    data.sort(key=lambda pair: len(pair[0]) + len(pair[1]))
    batches = [data[i:i+8] for i in range(0, len(data), 8)]
    rng.shuffle(batches)
    return batches


def batch_ids(batch, pad):
    tokens = [x + y for x, y in batch]
    length = max(map(len, tokens))
    inputs = [seq[:-1] + [pad] * (length - len(seq)) for seq in tokens]
    indices = [i * (length - 1) + j for i, (x, y) in enumerate(batch)
               for j in range(len(x) - 1, len(x) + len(y) - 1)]
    targets = [t for _, y in batch for t in y]
    return inputs, indices, targets


def parse(text):
    try:
        calls = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(calls, list):
        return None
    result = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            return None
        args = call.get("arguments", {})
        if not isinstance(args, dict):
            return None
        result.append({"name": call["name"], "arguments": args})
    return result


def write_answers(rows, texts, path):
    with Path(path).open("w", encoding="utf-8") as f:
        for row, text in zip(rows, texts, strict=True):
            f.write(compact({"id": row["id"], "calls": parse(text)}) + "\n")


def load_base(dtype, quant):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    options = {}
    if quant:
        dtype = torch.float16
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        )
    return AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=dtype, device_map={"": 0}, **options
    )
