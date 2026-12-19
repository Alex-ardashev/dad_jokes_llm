import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV)


def load_base():
    return AutoModelForCausalLM.from_pretrained(MODEL, revision=REV)


def prompt(setup):
    return tokenizer.apply_chat_template([
        {"role": "system", "content": "Finish the dad joke with one short punchline."},
        {"role": "user", "content": setup.strip()},
    ], add_generation_prompt=True)


def complete(model, setup, cache=True):
    inputs = torch.tensor([prompt(setup)], device=model.device)
    output = model.generate(inputs, attention_mask=torch.ones_like(inputs),
                            do_sample=False, max_new_tokens=32, use_cache=cache,
                            pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, inputs.size(1):], skip_special_tokens=True).strip()
