import argparse

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from common import MODEL, REVISION, examples, load_base, prompt, read, write_answers


@torch.inference_mode()
def predict(args):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = load_base(torch.float16, args.quant)
    if args.adapter != "none":
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    rows = read(args.input)
    demos = examples(args.three) if args.three else []
    prompts = [prompt(tok, r, demos) for r in rows]
    texts = []
    for i in range(0, len(rows), 8):
        batch = tok.pad({"input_ids": prompts[i:i+8]}, padding=True, return_tensors="pt").to("cuda")
        out = model.generate(**batch, max_new_tokens=256, do_sample=False, num_beams=1,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                             temperature=None, top_p=None, top_k=None)
        texts.extend(tok.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True))
    write_answers(rows, texts, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--three")
    parser.add_argument("--quant", action="store_true")
    predict(parser.parse_args())
