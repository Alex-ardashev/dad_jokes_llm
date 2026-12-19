---
base_model: HuggingFaceTB/SmolLM2-135M-Instruct
library_name: peft
datasets:
- shuttie/dadjokes
license: apache-2.0
---
# Dad joke adapter

This LoRA adapter modifies [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct).
It learned from 512 question and punchline pairs from [shuttie/dadjokes](https://huggingface.co/datasets/shuttie/dadjokes), based on Oktay Ozturk's Reddit Dad Jokes dataset.
The weights contain only the update. See the [experiment](../README.md) for the exact base revision, evaluation, and local API.
The model can repeat the question, miss the pun, or produce offensive text.
