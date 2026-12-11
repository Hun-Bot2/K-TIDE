"""Adaptive full fine-tuning: the training budget follows the task metric, not the loss.

Plan (one JSON file, every number is configurable):
  1. Rung: each arm (learning rate) trains `rung_epochs` at a constant learning rate after a short
     warmup. After every epoch the model answers the Dev questions with the professor's own
     greedy `answer_questions`, and the answers are scored with ktide.train.task_metric.
  2. Halving: the arm with the best Dev proxy survives; another arm also survives (up to `keep`)
     unless the paired bootstrap says the leader is better with probability >= `drop_p`.
     This is successive halving (Jamieson & Talwalkar 2015) with one rung; a statistical keep
     rule replaces "keep the top 1/eta" because 156 Dev items cannot separate close arms.
  3. Continue: survivors resume from the rung checkpoint (same optimizer state) and train one
     epoch at a time. Early stopping on the task metric: when the Dev proxy has not improved
     for `patience` epochs (after `min_epochs`), or at `max_epochs - cooldown_epochs`, the
     learning rate decays linearly to 0 over `cooldown_epochs` (constant LR + cooldown,
     Hägele et al. 2024: lets the length be chosen during training).
  4. Candidates: the best stable-phase weights and the post-cooldown weights of every
     survivor are ranked by the Dev proxy; the top `candidates` are kept for packaging and the
     final Codex judgment (paired bootstrap, Koehn 2004) outside this run.

Only Dev references are read. Test and Gold questions are answered later by the packaged
candidates and judged outside the notebook, once.

Usage:
    python -m ktide.train.adaptive --plan plan.json
Outputs (in plan["out"]): <arm>/history.json, <arm>/epochs/e<k>.json (answers and item scores),
<arm>/<snapshot>/model (FP16 weights), decisions.json, candidates.json.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import time
from pathlib import Path

from ktide.train.sft import new_run_id
from ktide.train.task_metric import paired_bootstrap, summarize

DEFAULTS = {
    "base": "Qwen/Qwen2.5-1.5B-Instruct",
    "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "variant": "preserved",
    "batch": 8,
    "accum": 4,
    "max_len": 256,
    "warmup_steps": 30,
    "val_ratio": 0.05,
    "seed": 42,
    "split_seed": 42,
    "rung_epochs": 2,
    "keep": 2,
    "drop_p": 0.9,
    "min_epochs": 3,
    "max_epochs": 10,
    "patience": 2,
    "cooldown_epochs": 1,
    "candidates": 3,
    "wandb": None,  # {"project": "K-TIDE", "group": "..."} to log
    "model_path": None,  # smoke tests: a tiny local model instead of the base weights
    "limit_train": None,  # smoke tests: first N training rows
    "limit_refs": None,  # smoke tests: first N Dev items
}


def lr_factor(step: int, sched: dict) -> float:
    """Warmup, then constant; once `decay_start` is set, linear decay to 0 over `decay_steps`."""
    if step < sched["warmup"]:
        return (step + 1) / sched["warmup"]
    if sched.get("decay_start") is None:
        return 1.0
    return max(0.0, 1.0 - (step - sched["decay_start"]) / sched["decay_steps"])


def next_phase(state: dict, epoch: int, score: float, plan: dict) -> str:
    """Early-stopping state machine for the continue stage. Mutates state; returns an action:
    'improved', 'none', 'start_cooldown' or 'finish'."""
    if state["phase"] == "cooldown":
        return "finish" if epoch >= state["cooldown_end"] else "none"
    action = "none"
    if score > state["best"]:
        state.update(best=score, best_epoch=epoch, bad=0)
        action = "improved"
    else:
        state["bad"] += 1
    stalled = epoch >= plan["min_epochs"] and state["bad"] >= plan["patience"]
    if stalled or epoch >= plan["max_epochs"] - plan["cooldown_epochs"]:
        state.update(phase="cooldown", cooldown_end=epoch + plan["cooldown_epochs"])
        return "start_cooldown" if action == "none" else "improved+start_cooldown"
    return action


def survivors(rung: dict[str, list[float]], keep: int, drop_p: float) -> tuple[list[str], dict]:
    """rung: arm -> per-item Dev proxy at the rung epoch (same item order)."""
    order = sorted(rung, key=lambda a: sum(rung[a]), reverse=True)
    leader, kept, tests = order[0], [order[0]], {}
    for arm in order[1:]:
        t = paired_bootstrap(rung[leader], rung[arm])
        tests[arm] = t
        if len(kept) < keep and t["p_a_better"] < drop_p:
            kept.append(arm)
    return kept, {"leader": leader, "order": order, "vs_leader": tests, "kept": kept}


def save_fp16(model, folder: Path, plan: dict, meta: dict) -> None:
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().to(torch.float16) for k, v in model.state_dict().items()}
    if getattr(model.config, "tie_word_embeddings", False):
        sd.pop("lm_head.weight", None)
    model.save_pretrained(folder / "model", state_dict=sd, safe_serialization=True)
    cfg_path = folder / "model" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    for key in ("dtype", "torch_dtype"):
        if key in cfg:
            cfg[key] = "float16"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    # ktide.train.export reads base and revision from <model>/../train_config.json
    (folder / "train_config.json").write_text(json.dumps(
        {"base": plan["base"], "revision": plan["revision"], "init_model": None, **meta}, indent=1))


class Run:
    def __init__(self, plan: dict):
        import torch
        from transformers import AutoTokenizer

        from ktide.professor import load_professor_notebook
        from ktide.train.data import build, load_qa

        self.plan = plan
        self.out = Path(plan["out"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.tok = AutoTokenizer.from_pretrained(plan["base"], revision=plan["revision"])
        self.gen_tok = AutoTokenizer.from_pretrained(plan["base"], revision=plan["revision"])
        self.gen_tok.padding_side = "left"
        nb = load_professor_notebook()
        self.answer_questions = nb.fn("answer_questions")
        rows = load_qa([Path(p) for p in plan["qa"]], plan["variant"])
        extra = load_qa([Path(p) for p in plan.get("extra", [])], plan["variant"])
        stats: dict = {}
        self.train, self.val = build(self.tok, nb.research_system_prompt, rows, plan["max_len"],
                                     plan["val_ratio"], plan["split_seed"], extra_rows=extra,
                                     stats=stats)
        self.refs = json.loads(Path(plan["refs"]).read_text(encoding="utf-8"))
        if plan["limit_train"]:
            self.train = self.train[: plan["limit_train"]]
        if plan["limit_refs"]:
            self.refs = self.refs[: plan["limit_refs"]]
        self.data_stats = {"n_train": len(self.train), "n_val": len(self.val), **stats}
        self.cuda = torch.cuda.is_available()
        self.bf16 = self.cuda and torch.cuda.get_device_capability(0) >= (8, 0)
        print(json.dumps(self.data_stats))

    # ---------- evaluation ----------
    def dev_eval(self, model) -> tuple[dict, dict, dict]:
        import torch

        was_training = model.training
        model.eval()
        model.config.use_cache = True
        t0 = time.time()
        amp = (torch.autocast("cuda", dtype=torch.bfloat16 if self.bf16 else torch.float16)
               if self.cuda else contextlib.nullcontext())
        with amp:
            texts = self.answer_questions(model, self.gen_tok, [r["question"] for r in self.refs])
        model.config.use_cache = False
        if was_training:
            model.train()
        answers = {r["id"]: a for r, a in zip(self.refs, texts, strict=True)}
        metrics, per = summarize(answers, self.refs)
        metrics["eval_seconds"] = round(time.time() - t0, 1)
        return metrics, per, answers

    # ---------- one arm ----------
    def train_arm(self, arm: dict, mode: str, resume: Path | None = None) -> dict:
        import torch
        from torch.optim.lr_scheduler import LambdaLR
        from transformers import (
            AutoModelForCausalLM,
            Trainer,
            TrainerCallback,
            TrainingArguments,
            set_seed,
        )

        from ktide.train.data import Collator

        plan, run = self.plan, self
        adir = self.out / arm["name"]
        (adir / "epochs").mkdir(parents=True, exist_ok=True)
        hist_path = adir / "history.json"
        hist = json.loads(hist_path.read_text()) if hist_path.exists() else {
            "arm": arm, "epochs": [], "snapshots": [], "phase": "stable", "best": -1.0,
            "best_epoch": None, "bad": 0, "sched": {"warmup": plan["warmup_steps"]}}
        set_seed(plan["seed"])

        wb = None
        if plan.get("wandb"):
            import wandb

            os.environ["WANDB_LOG_MODEL"] = "false"
            os.environ["WANDB_WATCH"] = "false"
            hist.setdefault("wandb_id", new_run_id())  # wandb.util.generate_id is gone in new wandb
            wb = wandb.init(project=plan["wandb"].get("project", "K-TIDE"),
                            entity=plan["wandb"].get("entity"), group=plan["wandb"].get("group"),
                            name=f"{plan['name']} · {arm['name']}", id=hist["wandb_id"],
                            resume="allow", job_type="training",
                            config={"plan": {k: v for k, v in plan.items() if k != "arms"},
                                    "arm": arm, "data": self.data_stats})

        source = ({"pretrained_model_name_or_path": plan["model_path"]} if plan["model_path"]
                  else {"pretrained_model_name_or_path": plan["base"], "revision": plan["revision"]})
        model = AutoModelForCausalLM.from_pretrained(
            **source, dtype=torch.float32, attn_implementation="sdpa",
            device_map={"": 0} if self.cuda else None)
        model.config.use_cache = False
        sched = hist["sched"]

        class AdaptiveTrainer(Trainer):
            def create_scheduler(self, num_training_steps, optimizer=None):
                if self.lr_scheduler is None:
                    self.lr_scheduler = LambdaLR(optimizer or self.optimizer,
                                                 lambda s: lr_factor(s, sched))
                return self.lr_scheduler

        class DS(torch.utils.data.Dataset):
            def __init__(self, d):
                self.d = d

            def __len__(self):
                return len(self.d)

            def __getitem__(self, i):
                return self.d[i]

        def save_hist():
            hist_path.write_text(json.dumps(hist, ensure_ascii=False, indent=1))

        class EpochEval(TrainerCallback):
            def on_epoch_end(self, args, state, control, model=None, **kw):
                epoch = int(round(state.epoch))
                metrics, per, answers = run.dev_eval(model)
                steps_per_epoch = math.ceil(state.max_steps / args.num_train_epochs)
                lr = kw["lr_scheduler"].get_last_lr()[0]
                row = {"epoch": epoch, "step": state.global_step, "lr": lr, "mode": mode,
                       "phase": hist["phase"], **metrics}
                (adir / "epochs" / f"e{epoch}.json").write_text(json.dumps(
                    {"metrics": row, "per_item": per, "answers": answers}, ensure_ascii=False))
                action = "none"
                if mode == "rung":
                    if epoch >= plan["rung_epochs"]:  # the rung score is the starting best
                        hist.update(best=metrics["proxy"], best_epoch=epoch)
                        control.should_save = True
                        control.should_training_stop = True
                        action = "rung_end+improved"
                else:
                    action = next_phase(hist, epoch, metrics["proxy"], plan)
                if "improved" in action:
                    save_fp16(model, adir / "best", plan, {"arm": arm, "epoch": epoch,
                                                           "proxy": metrics["proxy"]})
                    hist["snapshots"] = [s for s in hist["snapshots"] if s["kind"] != "best"]
                    hist["snapshots"].append({"kind": "best", "epoch": epoch,
                                              "proxy": metrics["proxy"],
                                              "path": str(adir / "best")})
                if "start_cooldown" in action:
                    sched.update(decay_start=state.global_step,
                                 decay_steps=steps_per_epoch * plan["cooldown_epochs"])
                if action == "finish":
                    save_fp16(model, adir / "cooldown", plan, {"arm": arm, "epoch": epoch,
                                                               "proxy": metrics["proxy"]})
                    hist["snapshots"].append({"kind": "cooldown", "epoch": epoch,
                                              "proxy": metrics["proxy"],
                                              "path": str(adir / "cooldown")})
                    control.should_training_stop = True
                row["action"] = action
                hist["epochs"].append(row)
                save_hist()
                print(f"[adaptive] {arm['name']} epoch {epoch} proxy {metrics['proxy']:.4f} "
                      f"lr {lr:.2e} {action}", flush=True)
                if wb:
                    wb.log({f"dev/{k}": v for k, v in metrics.items()}
                           | {"dev/epoch": epoch, "dev/lr": lr, "dev/best_proxy": hist["best"],
                              "train/global_step": state.global_step})

        targs = TrainingArguments(
            output_dir=str(adir / "trainer"), num_train_epochs=plan["max_epochs"],
            per_device_train_batch_size=plan["batch"], gradient_accumulation_steps=plan["accum"],
            learning_rate=arm["lr"], weight_decay=0.0, gradient_checkpointing=True,
            logging_steps=10, eval_strategy="epoch" if self.val else "no",
            per_device_eval_batch_size=plan["batch"], save_strategy="no",
            report_to=["wandb"] if wb else [], seed=plan["seed"], bf16=self.bf16,
            fp16=self.cuda and not self.bf16, use_cpu=not self.cuda, optim="adamw_torch", dataloader_num_workers=0,
            remove_unused_columns=False, save_only_model=False, disable_tqdm=True)
        trainer = AdaptiveTrainer(model=model, args=targs, train_dataset=DS(self.train),
                                  eval_dataset=DS(self.val) if self.val else None,
                                  data_collator=Collator(self.tok.pad_token_id),
                                  callbacks=[EpochEval()])
        t0 = time.time()
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        hist.setdefault("seconds", {})[mode] = round(time.time() - t0, 1)
        ckpts = sorted((adir / "trainer").glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[1]))
        hist["checkpoint"] = str(ckpts[-1]) if mode == "rung" and ckpts else None
        save_hist()
        if wb:
            wb.summary.update({"best_proxy": hist["best"], "best_epoch": hist["best_epoch"]})
            wb.finish()
        del trainer, model
        torch.cuda.empty_cache()
        return hist

    # ---------- the whole plan ----------
    def run(self) -> dict:
        plan = self.plan
        decisions = {"plan": plan, "data": self.data_stats, "started": time.time()}
        rung = {}
        for arm in plan["arms"]:
            h = self.train_arm(arm, "rung")
            last = json.loads((self.out / arm["name"] / "epochs" /
                               f"e{plan['rung_epochs']}.json").read_text())
            rung[arm["name"]] = [last["per_item"][r["id"]] for r in self.refs]
            decisions.setdefault("rung", {})[arm["name"]] = h["epochs"][-1]
        kept, halving = survivors(rung, plan["keep"], plan["drop_p"])
        decisions["halving"] = halving
        (self.out / "decisions.json").write_text(json.dumps(decisions, indent=1, default=str))
        print("[adaptive] survivors:", kept, flush=True)
        for arm in plan["arms"]:  # free disk: dropped arms lose their resume checkpoint
            if arm["name"] not in kept:
                shutil.rmtree(self.out / arm["name"] / "trainer", ignore_errors=True)
                shutil.rmtree(self.out / arm["name"] / "best", ignore_errors=True)

        snaps = []
        for arm in plan["arms"]:
            if arm["name"] not in kept:
                continue
            hist = json.loads((self.out / arm["name"] / "history.json").read_text())
            h = self.train_arm(arm, "continue", resume=Path(hist["checkpoint"]))
            shutil.rmtree(self.out / arm["name"] / "trainer", ignore_errors=True)
            decisions.setdefault("continue", {})[arm["name"]] = {
                "epochs": [{k: e[k] for k in ("epoch", "proxy", "lr", "action")}
                           for e in h["epochs"]], "snapshots": h["snapshots"]}
            snaps += [s | {"arm": arm["name"]} for s in h["snapshots"]]
        snaps.sort(key=lambda s: s["proxy"], reverse=True)
        chosen = snaps[: plan["candidates"]]
        for s in snaps[plan["candidates"]:]:
            shutil.rmtree(s["path"], ignore_errors=True)
        for i, s in enumerate(chosen):
            s["name"] = f"{s['arm']}_{s['kind']}_e{s['epoch']}"
            s["rank"] = i + 1
        decisions["candidates"] = chosen
        decisions["seconds"] = round(time.time() - decisions.pop("started"), 1)
        (self.out / "decisions.json").write_text(json.dumps(decisions, indent=1, default=str))
        (self.out / "candidates.json").write_text(json.dumps(chosen, indent=1))
        return decisions


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    args = ap.parse_args(argv)
    plan = DEFAULTS | json.loads(args.plan.read_text())
    Run(plan).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
