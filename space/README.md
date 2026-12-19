---
title: Dad Joke Lab
emoji: 🥸
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: Turn a question into a dad joke with Nemotron.
models:
- AlexonDmz/nemotron-dad-jokes
- nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16
datasets:
- shuttie/dadjokes
---

# Dad Joke Lab

[GitHub project](https://github.com/Alex-ardashev/dad_jokes_llm) · [Adapter](https://huggingface.co/AlexonDmz/nemotron-dad-jokes) · [Evaluation](https://github.com/Alex-ardashev/dad_jokes_llm/blob/main/nemotron-results.json)

Enter a short English question or select an example. Click **Create punchline** or press Enter. Click again to sample a different punchline. The fine-tuned NVIDIA Nemotron 3.5 Bolt model uses a 40-token limit. The Space uses BF16. The notebook evaluates with 4-bit NF4, so the answers can differ.

The app uses Hugging Face ZeroGPU. Availability and usage quotas depend on Hugging Face. The app checks up to eight candidates against the last 20 answers in the current session. It ignores case, spaces and punctuation. If all candidates repeat, it asks for another try. The app does not save prompts. The host processes requests. Avoid personal information. Outputs can be offensive or inaccurate.
