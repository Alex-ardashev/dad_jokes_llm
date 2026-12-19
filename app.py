from threading import Lock

from fastapi import FastAPI, HTTPException, Query
from peft import PeftModel

from model import DEVICE, complete, load_base, tokenizer

app = FastAPI(title="Dad joke completion")
model = PeftModel.from_pretrained(load_base(), "adapter").merge_and_unload().to(DEVICE).eval()
lock = Lock()


@app.get("/joke")
def joke(setup: str = Query(min_length=1, max_length=160)):
    if not setup.strip() or any(token in setup for token in tokenizer.all_special_tokens):
        raise HTTPException(422, "Enter a plain text joke setup.")
    with lock:
        return {"punchline": complete(model, setup)}
