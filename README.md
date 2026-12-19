# Dad Joke Lab

[**Try the live demo**](https://huggingface.co/spaces/AlexonDmz/dad-jokes-llm) · [Download the adapter](https://huggingface.co/AlexonDmz/nemotron-dad-jokes) · [Open training in Colab](https://colab.research.google.com/github/Alex-ardashev/dad_jokes_llm/blob/main/train.ipynb) · [Review the results](nemotron-results.json)

Enter a short question or select an example in the demo. Click **Create punchline** or press Enter to finish the joke with NVIDIA Nemotron, fine-tuned on 8,192 dad jokes.

## Interactive deployment

The [Gradio app](space/app.py) runs on Hugging Face ZeroGPU. Each request to `/punchline` generates one answer with the trained LoRA adapter enabled. The demo uses BF16 weights, randomized sampling and a 40-token limit. Click again for a different punchline. The 4-bit training notebook can produce different answers.

The app checks up to eight candidates against the last 20 answers in the current session. It ignores case, spaces and punctuation. If all candidates repeat, it asks for another try. The app does not save questions. Hugging Face processes requests and applies usage limits. Avoid entering private information. The training data comes from Reddit and responses can be offensive.

To reproduce the deployment, copy the contents of [space/](space/) to a Gradio Space with Python 3.12 and ZeroGPU. The code pins the base model and adapter revisions. Both are public. No Hugging Face token is required to load them.

## NVIDIA Nemotron 3.5 Bolt E2B experiment

The [training notebook](train.ipynb) trains the text model from [NVIDIA Nemotron 3.5 Bolt E2B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16) with [4-bit QLoRA](https://huggingface.co/docs/peft/developer_guides/quantization). The source is [shuttie/dadjokes](https://huggingface.co/datasets/shuttie/dadjokes). After filtering and deduplication, the experiment uses 8,192 training jokes, 128 validation jokes and 128 test jokes. The notebook disables thinking and scores only the punchline and end-of-turn token.

The LoRA configuration uses rank 16, alpha 32 and 5% dropout on attention and feed-forward projections. The optimizer is AdamW with a learning rate of 0.0001 and an effective batch size of 16. The [adapter repository](https://huggingface.co/AlexonDmz/nemotron-dad-jokes/tree/main) includes the OpenMDW 1.1 license and model attribution.

### Results

One epoch on an NVIDIA L4 took 512 optimizer updates. The adapter trained 24,158,208 parameters (0.52% of the text model with adapters). The notebook estimated 1.42 Colab compute units from budget entry through evaluation. This excludes setup and file transfer.

| Validation step | 128 | 256 | 384 | 512 |
| --- | ---: | ---: | ---: | ---: |
| Validation loss | 3.172 | 3.045 | 3.027 | 2.940 |

The final checkpoint had the lowest validation loss. **Test loss fell from 6.473 to 2.931** on the same 128 setups.

> **What is it called when you have to pay to cough?**<br>
> Base model — A cough-trol!<br>
> Adapted model — A cough fee

The adapter also produced weak answers such as “In a ant-room” for “Where do ants live?” The [eight comparisons and run metadata](nemotron-results.json) contain no reviewer votes. The loss reduction shows a better fit to reference text. Humor quality remains unverified.

### Reproduce the experiment

1. Start a fresh session with an L4 or A100. The notebook requires native BF16 support. Enter the current compute unit rate and a planning budget.
2. Run through cell 9. The first 10 updates estimate the cost of 512 updates. The estimate excludes startup before cell 2 and idle time after the report. It cannot stop Colab billing.
3. Continue in cell 10 if the estimate fits. The notebook keeps the adapter with the lowest validation loss at the scheduled checks.
4. Rate eight pairs in cells 11 and 12. Download the ZIP and disconnect the runtime. Load the adapter with the same NVIDIA model and chat template.

The [previous Qwen notebook](qwen.ipynb) is available for comparison. Compare each adapter against its own base model. The starter uses a different tokenizer and test sample. Its loss values are not directly comparable.

## SmolLM2 starter and local API

[Open the starter in Colab](https://colab.research.google.com/github/Alex-ardashev/dad_jokes_llm/blob/main/starter.ipynb) · [Inspect all five comparisons](results.json)

I gave SmolLM2 a joke setup and trained it to predict the punchline. The adapted model learned to give shorter answers. Its wordplay still needs work.

> **Why did the bicycle fall over?**<br>
> Base model — The bicycle fell over because it was not properly secured to the ground.<br>
> LoRA — Because it was too heavy

The familiar pun is “two-tired.” Neither model found it.

### SmolLM2 results

| Measure | Base | Merged LoRA |
|---|---:|---:|
| Test loss per target token, lower is better | 6.449 | 4.028 |
| Trainable parameters during this run | 0 | 460,800 |

On Apple MPS, the merged model took 1.350 seconds without caching and 1.061 seconds with caching for the five prompts. Both modes gave the same answers. These are medians of three runs after warm-up. Compare cache modes within one model. The two models generate different numbers of tokens.

The test set contains 96 examples. The score is mean cross-entropy in natural log units over punchlines and end tokens. A lower score means the model gave the reference tokens higher probability on average. Many punchlines can fit the same setup. This metric cannot measure humor.

The five prompts in the comparison are illustrative. Familiar jokes may occur in pretraining or in similar forms in the training data. For a stronger evaluation, collect new setups and ask reviewers to rate anonymous pairs for relevance, wordplay, and repetition. Randomize the answer order.

### SmolLM2 pipeline

1. **Prepare the data.** [train.py](train.py) downloads [shuttie/dadjokes](https://huggingface.co/datasets/shuttie/dadjokes), derived from Oktay Ozturk’s Reddit Dad Jokes. It samples the test split first. It excludes normalized matches for either setup or answer when it selects 512 training pairs. The question filter limits the range of jokes. Reddit content can be offensive.
2. **Inspect tokenization.** [model.py](model.py) uses the chat template from [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct). The input limit for training is 64 tokens including the answer. The label mask excludes the prompt and padding. Otherwise, prompt tokens could dominate the score.
3. **Train the adapter.** LoRA adds two small matrices to each query and value projection. Only 0.34% of parameters change. Rank is 8 and alpha is 16. One epoch takes 64 updates with batch size 8, AdamW, learning rate 0.0005, and seed 42. The base model fits in memory at full precision. QLoRA is an optional follow-up for a larger model with quantized weights.
4. **Evaluate.** [compare.py](compare.py) loads the saved adapter and merges it into the base model. Both models use greedy decoding with a limit of 32 new tokens. The same test examples and masks apply to both.
5. **Serve.** [app.py](app.py) merges once at startup and uses a key and value cache during generation. The API accepts one setup per request and processes one generation at a time.

### Run the SmolLM2 API locally

Use Python 3.11. The first run downloads public files from Hugging Face. No token is required. The scripts select CUDA, Apple MPS, or CPU in that order.

```sh
git clone https://github.com/Alex-ardashev/dad_jokes_llm.git
cd dad_jokes_llm
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8765
```

Open [the local API](http://127.0.0.1:8765/docs) and select **GET /joke**. Or use a second terminal.

```sh
curl -G --data-urlencode 'setup=Why did the bicycle fall over?' http://127.0.0.1:8765/joke
```

Stop the server with Ctrl+C. To reproduce the experiment, run the commands below in the same environment. Training replaces the local adapter files. The starter notebook saves a separate copy in `my_adapter/`.

```sh
python train.py
python compare.py > new-results.json
```

The recorded run used Apple MPS. Hardware and library versions can change the results. Colab uses its installed PyTorch build. Check the runtime cost before you connect.
