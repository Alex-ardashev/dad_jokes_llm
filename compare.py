import json
from statistics import median
from time import perf_counter

from peft import PeftModel

from model import DEVICE, complete, load_base
from train import examples, score

SETUPS = [
    "Why did the bicycle fall over?",
    "What do you call a bear with no teeth?",
    "Why did the computer go to the doctor?",
    "Why did the tomato blush?",
    "How does a penguin build its house?",
]


def compare(model, test):
    times = {False: [], True: []}
    answers = {}
    for cache in times:
        complete(model, SETUPS[0], cache)
    for i in range(3):
        for cache in [bool(i % 2), not bool(i % 2)]:
            start = perf_counter()
            answers[cache] = [complete(model, q, cache) for q in SETUPS]
            times[cache].append(perf_counter() - start)
    return {
        "uncached_s": round(median(times[False]), 3),
        "cached_s": round(median(times[True]), 3),
        "same_outputs": answers[True] == answers[False],
        "answers": answers[True],
        "loss": score(model, test),
    }


if __name__ == "__main__":
    test = examples("test", 96, set())
    model = load_base().to(DEVICE).eval()
    base = compare(model, test)
    merged = PeftModel.from_pretrained(model, "adapter").merge_and_unload().eval()
    tuned = compare(merged, test)
    print(json.dumps(dict(device=DEVICE, setups=SETUPS, base=base, merged=tuned), indent=2))
