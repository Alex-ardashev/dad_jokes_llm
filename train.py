import csv
import random
import re

import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from transformers import set_seed

from model import DEVICE, load_base, prompt, tokenizer

SEED = 42
DATA_REV = "6e7d1330cafd54d51dca0dbab2224f64a6f275b4"


def examples(split, count, seen):
    file = hf_hub_download("shuttie/dadjokes", split + ".csv", repo_type="dataset", revision=DATA_REV)
    with open(file, encoding="utf8") as source:
        rows = list(csv.DictReader(source))
    random.Random(SEED).shuffle(rows)
    result = []
    for row in rows:
        setup, answer = (row[k].strip() for k in ("question", "response"))
        keys = {re.sub(r"\W+", "", s.casefold()) for s in (setup, answer)}
        if "" in keys or seen & keys or "http" in (setup + answer).lower():
            continue
        if not re.match(r"^(why|what|how|where|when|who)\b", setup, re.I):
            continue
        prefix = prompt(setup)
        target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prefix + target) > 64 or len(target) > 32:
            continue
        seen.update(keys)
        result.append((prefix + target, [-100] * len(prefix) + target))
        if len(result) == count:
            return result
    raise ValueError(f"Only {len(result)} usable {split} examples")


def batches(data, size=8):
    for start in range(0, len(data), size):
        rows = data[start:start + size]
        width = max(len(x) for x, _ in rows)
        def pad(values, fill):
            return torch.tensor([v + [fill] * (width - len(v)) for v in values], device=DEVICE)
        yield dict(input_ids=pad([x for x, _ in rows], tokenizer.eos_token_id),
                   attention_mask=pad([[1] * len(x) for x, _ in rows], 0),
                   labels=pad([y for _, y in rows], -100))


@torch.no_grad()
def score(model, data):
    model.eval()
    total = tokens = 0
    for batch in batches(data):
        n = (batch["labels"] != -100).sum().item()
        total += model(**batch, use_cache=False).loss.item() * n
        tokens += n
    return total / tokens


def fit(model, data):
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0005)
    for step, batch in enumerate(batches(data), 1):
        optimizer.zero_grad()
        loss = model(**batch, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0:
            print(step, round(loss.item(), 3), flush=True)


if __name__ == "__main__":
    set_seed(SEED)
    seen = set()
    test = examples("test", 96, seen)
    train = examples("train", 512, seen)
    print(DEVICE, len(train), len(test))
    model = load_base().to(DEVICE)
    baseline = score(model, test)
    print("Base", baseline, flush=True)
    config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    fit(model, train)
    model.save_pretrained("adapter")
    tuned = score(model, test)
    print("LoRA", tuned, flush=True)
