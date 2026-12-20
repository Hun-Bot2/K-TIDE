"""Standalone synthetic Korean comparison task. No private evaluation dependencies."""

import argparse
import json
import random
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SYSTEM = "두 수를 비교하여 참 또는 거짓 한 단어로만 답하세요."
LABELS = ("거짓", "참")


def examples():
    pairs = [(x, y) for x in range(1, 31) for y in range(x + 1, 31)]
    random.Random(42).shuffle(pairs)
    rows = []
    for x, y in pairs[:80]:
        for a, b in [(x, y), (y, x)]:
            rows.append(dict(id=f"{a}-{b}", question=f"{a} > {b}", answer=LABELS[a > b]))
    # Both orientations of a pair stay in the same split.
    return rows[:128], rows[128:]


def score(rows, predictions):
    expected = {r["id"]: r["answer"] for r in rows}
    if not expected or len(expected) != len(rows):
        raise ValueError("invalid evaluation IDs")
    seen = set()
    correct = invalid = 0
    for p in predictions:
        key = p["id"]
        if key not in expected or key in seen:
            raise ValueError("unexpected or duplicate prediction ID")
        seen.add(key)
        value = p["output"].strip()
        correct += value == expected[key]
        invalid += value not in LABELS
    if seen != expected.keys():
        raise ValueError("missing prediction IDs")
    return dict(n=len(rows), correct=correct, invalid=invalid, accuracy=correct / len(rows))


def preflight(tok):
    """Check real assistant boundaries and a toy verdict-first loss allocation."""
    from ktide.train.data import IGNORE, encode

    train, test = examples()
    lengths = []
    counts = {arm: [0, 0] for arm in ("symmetric", "false", "true")}
    for i, row in enumerate(train + test):
        verdict = row["answer"]
        direct = encode(tok, SYSTEM, row["question"], verdict, 128)
        target = [v for v in direct["labels"] if v != IGNORE]
        if tok.decode(target) != verdict + "<|im_end|>":
            raise ValueError("unexpected answer boundary")
        lengths.append(len(direct["input_ids"]))
        if i >= len(train):
            continue
        x, y = sorted(map(int, row["id"].split("-")))
        answer = f"{verdict}\n{x} < {y}"
        full = encode(tok, SYSTEM, row["question"], answer, 128)
        prefix = direct["input_ids"][:-1]
        if full["input_ids"][: len(prefix)] != prefix:
            raise ValueError("verdict tokenization changes before explanation")
        # Ignore the prompt, separator and EOS. Both members have the same proof.
        if tok.decode(full["input_ids"][len(prefix) : len(prefix) + 1]) != "\n":
            raise ValueError("separator is not a single token")
        proof = full["input_ids"][len(prefix) + 1 : -1]
        truth = int(verdict == LABELS[1])
        for arm, bins in counts.items():
            chosen = i // 2 % 2 if arm == "symmetric" else int(arm == "true")
            if truth == chosen:
                bins[truth] += len(proof)
    if len({sum(v) for v in counts.values()}) != 1:
        raise ValueError("unequal explanation token budgets")
    return dict(rows=len(lengths), max_tokens=max(lengths), proof_tokens_false_true=counts)


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run(mode, out, adapter):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Model execution requires a dedicated CUDA Pod")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    from ktide.train.data import Collator, encode

    out.mkdir(parents=True, exist_ok=False)
    train, test = examples()
    set_seed(42)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=dtype).to("cuda")
    config = dict(
        model=MODEL,
        revision=REVISION,
        seed=42,
        mode=mode,
        adapter=str(adapter) if adapter else None,
        dtype=str(dtype),
        gpu=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        train_rows=len(train),
        test_rows=len(test),
        max_new_tokens=8,
    )
    save(out / "config.json", config)

    def evaluate(name):
        model.eval()
        predictions = []
        with torch.inference_mode():
            for r in test:
                messages = [
                    dict(role="system", content=SYSTEM),
                    dict(role="user", content=r["question"]),
                ]
                ids = tok.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True, return_tensors="pt"
                ).to("cuda")
                result = model.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=8,
                    pad_token_id=tok.pad_token_id,
                )
                output = tok.decode(result[0, ids.shape[1] :], skip_special_tokens=True)
                predictions.append(dict(id=r["id"], output=output))
        save(out / f"{name}.json", predictions)
        return score(test, predictions)

    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter))
    report = {"adapter" if adapter else "base": evaluate("adapter" if adapter else "base")}
    if mode == "train":
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]
            ),
        )
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        if not params or any(p.dtype != torch.float32 for p in params):
            raise RuntimeError("Expected trainable FP32 adapters")
        optim = torch.optim.AdamW(params, lr=1e-4)
        collate = Collator(tok.pad_token_id)
        samples = [encode(tok, SYSTEM, r["question"], r["answer"], 128) for r in train]
        random.Random(42).shuffle(samples)
        losses = []
        start = time.monotonic()
        for i in range(0, len(samples), 4):
            batch = {k: v.cuda() for k, v in collate(samples[i : i + 4]).items()}
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**batch, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optim.step()
            losses.append(loss.item())
        save(out / "training.json", dict(losses=losses, seconds=time.monotonic() - start))
        model.save_pretrained(out / "lora")
        report["adapter"] = evaluate("adapter")
    save(out / "metrics.json", report)
    print(json.dumps(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("check")
    sub.add_parser("preflight")
    sub.add_parser("score").add_argument("file", type=Path)
    for name in ("train", "infer"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True, type=Path)
        if name == "infer":
            p.add_argument("--adapter", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "preflight":
        from transformers import AutoTokenizer

        print(json.dumps(preflight(AutoTokenizer.from_pretrained(MODEL, revision=REVISION))))
        return
    if args.mode in ("train", "infer"):
        run(args.mode, args.out, getattr(args, "adapter", None))
        return
    _, test = examples()
    if args.mode == "check":
        # Deliberately constant synthetic fixture, never a model result.
        preds = [dict(id=r["id"], output=LABELS[0]) for r in test]
        print("Synthetic constant classifier:", score(test, preds))
    else:
        print(json.dumps(score(test, json.loads(args.file.read_text(encoding="utf-8")))))


if __name__ == "__main__":
    main()
