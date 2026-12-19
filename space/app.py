import spaces
import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoTokenizer, Gemma4ForCausalLM

BASE = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
REV = "a72c56a64fbff24246ca8ffb44e7e445c1d08631"
ADAPTER = "AlexonDmz/nemotron-dad-jokes"
ADAPTER_REV = "29215b3526242039e95257fa64ec057e66fc652d"
SYSTEM = "Finish the dad joke with one short, playful pun. Give only the punchline."

tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
base, info = Gemma4ForCausalLM.from_pretrained(
    BASE, revision=REV, dtype=torch.bfloat16,
    key_mapping={r"^model\.language_model\.": "model."}, output_loading_info=True,
)
if any(info[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")):
    raise RuntimeError("The text checkpoint did not load correctly.")
# ZeroGPU assigns hardware only when a request starts.
model = PeftModel.from_pretrained(base, ADAPTER, revision=ADAPTER_REV, torch_device="cpu").eval()
model.to("cuda" if torch.cuda.is_available() else "cpu")


def encode(question):
    question = " ".join(question.split())
    if not question or len(question) > 160 or "<" in question or ">" in question:
        raise gr.Error("Enter a short question without angle brackets.")
    ids = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )
    if len(ids) > 112:
        raise gr.Error("Use a shorter setup.")
    return ids


@spaces.GPU(duration=30)
@torch.inference_mode()
def generate(ids):
    inputs = torch.tensor([ids], device=model.device)

    def complete():
        out = model.generate(
            inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=40,
            do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id,
            eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>"), 50],
        )
        return tok.decode(out[0, len(ids):], skip_special_tokens=True).strip() or "No reply. Try another question."

    tuned = complete()
    with model.disable_adapter():
        original = complete()
    return tuned, original


def compare(question):
    return generate(encode(question))


CSS = """
.gradio-container {max-width: 840px !important; margin: auto; padding: 32px 20px !important}
#mast {display:flex; align-items:center; gap:20px; margin: 12px 0 16px}
#mast svg {width:clamp(68px,12vw,102px); flex:none}
#mast h1 {font: bold clamp(32px,6vw,56px)/1.1 Georgia,serif;letter-spacing:-.04em;margin:0 0 8px}
#mast p {font-size:16px;line-height:1.45;margin:0}
#run {background:#ffc542; color:#211c15; font-weight:700; border:1px solid #d59a13}
#run:hover {background:#ffda80}
#tuned {border:2px solid #e8ad29}
#tuned textarea, #original textarea {font: 21px/1.4 Georgia,serif}
#notes {font-size:13px; margin-top:10px}
"""
with gr.Blocks(title="Dad Joke Lab", analytics_enabled=False) as demo:
    gr.HTML("""
    <div id="mast">
      <svg viewBox="0 0 100 100" aria-hidden="true">
        <circle cx="50" cy="50" r="48" fill="#ffc542"/>
        <g stroke="#281d11" stroke-width="4" fill="#fff9eb">
          <path d="M44 42Q50 38 56 42"/><circle cx="30" cy="42" r="14"/><circle cx="70" cy="42" r="14"/>
        </g>
        <g fill="#281d11"><circle cx="34" cy="42" r="5"/><circle cx="66" cy="42" r="5"/>
        <path d="M50 61C34 48 30 73 15 62Q26 86 50 71Q74 86 85 62C70 73 66 48 50 61"/></g>
      </svg>
      <div><h1>Dad Joke Lab</h1><p>One setup, two punchlines. Did fine-tuning make Nemotron funnier?</p></div>
    </div>""")
    setup = gr.Textbox(label="Your setup", value="Why couldn't the man fix his watch?",
                       max_length=160, lines=1, max_lines=1)
    gr.Examples([["How much room do fungi need to grow?"],
                 ["What is it called when you have to pay to cough?"],
                 ["Why did the bicycle fall over?"]], inputs=setup, label="Try a setup")
    run = gr.Button("Compare punchlines", variant="primary", elem_id="run")
    with gr.Row():
        tuned_box = gr.Textbox(label="Fine-tuned · 8,192 jokes", lines=3, interactive=False, elem_id="tuned")
        original_box = gr.Textbox(label="Original · Nemotron 3.5 Bolt", lines=3, interactive=False, elem_id="original")
    gr.on([run.click, setup.submit], compare, setup, [tuned_box, original_box],
          api_name="compare", concurrency_limit=1)
    gr.Markdown(
        "[GitHub project](https://github.com/Alex-ardashev/dad_jokes_llm) · "
        "[Model adapter](https://huggingface.co/AlexonDmz/nemotron-dad-jokes) · "
        "[Test results](https://github.com/Alex-ardashev/dad_jokes_llm/blob/main/nemotron-results.json)"
        "\n\nPublic demo. Keep personal information out of your setup. Replies can contain offensive material.",
        elem_id="notes",
    )

if __name__ == "__main__":
    demo.queue(max_size=12).launch(css=CSS, footer_links=[], run_history=False)
