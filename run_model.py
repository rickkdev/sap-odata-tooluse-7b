import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed

from corpus import SYSTEM, dataset
from scoring import score_row, summarize

BASE = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
SEED = 17


def messages(prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def model_for_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for QLoRA training and comparable GPU evaluation")
    return AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, torch_dtype=torch.float16, device_map={"": 0},
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                              bnb_4bit_use_double_quant=True,
                                              bnb_4bit_compute_dtype=torch.float16))


def train(model, tokenizer, target, epochs, initial):
    started = time.monotonic()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    if initial:
        model = PeftModel.from_pretrained(model, initial, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    rows = []
    for item in dataset("safety-train" if initial else "train"):
        prompt = messages(item["prompt"])
        prefix = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
        completion = json.dumps(item["expected"], ensure_ascii=False, separators=(",", ":"))
        full = tokenizer.apply_chat_template(prompt + [{"role": "assistant", "content": completion}], tokenize=True)
        if full[:len(prefix)] != prefix:
            raise RuntimeError("Assistant prompt is inconsistent with the training template")
        rows.append({"input_ids": full, "labels": [-100] * len(prefix) + full[len(prefix):]})
    tokenizer.padding_side = "right"

    def collate(batch):
        width = max(len(row["input_ids"]) for row in batch)
        delays = [width - len(row["input_ids"]) for row in batch]
        return {
            "input_ids": torch.tensor([row["input_ids"] + [tokenizer.pad_token_id] * n
                                       for row, n in zip(batch, delays)]),
            "labels": torch.tensor([row["labels"] + [-100] * n for row, n in zip(batch, delays)]),
            "attention_mask": torch.tensor([[1] * len(row["input_ids"]) + [0] * n
                                            for row, n in zip(batch, delays)]),
        }

    trainer = Trainer(
        model=model, train_dataset=rows, data_collator=collate,
        args=TrainingArguments(
            output_dir=str(target / "trainer"), num_train_epochs=epochs, per_device_train_batch_size=2,
            gradient_accumulation_steps=4, learning_rate=1e-4 if initial else 2e-4, warmup_ratio=0.08,
            lr_scheduler_type="cosine", fp16=True, max_grad_norm=1.0, optim="paged_adamw_8bit",
            seed=SEED, data_seed=SEED, save_strategy="no", logging_steps=2,
            gradient_checkpointing=True, report_to=[], disable_tqdm=True,
        ),
    )
    result = trainer.train()
    if not 0 < result.training_loss < float("inf"):
        raise RuntimeError(f"Non-finite or zero training loss: {result.training_loss}")
    adapter = target / "adapter"
    model.config.use_cache = True
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    (target / "training.json").write_text(json.dumps(
        {"rows": len(rows), "epochs": epochs, "optimizer_steps": result.global_step,
         "training_loss": result.training_loss, "seed": SEED, "seconds": round(time.monotonic() - started, 1),
         "gpu": torch.cuda.get_device_name()}, indent=2) + "\n")


@torch.inference_mode()
def evaluate(model, tokenizer, target, name, batch_size):
    tokenizer.padding_side = "left"
    model.eval()
    records = []
    rows = dataset("eval")
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompts = [tokenizer.apply_chat_template(messages(item["prompt"]), tokenize=False,
                                                 add_generation_prompt=True) for item in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        tokens = model.generate(**inputs, do_sample=False, temperature=None, top_p=None, top_k=None,
                                max_new_tokens=192, pad_token_id=tokenizer.pad_token_id, use_cache=True)
        outputs = tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        records.extend(item | {"output": raw, "scores": score_row(item["expected"], raw)}
                       for item, raw in zip(batch, outputs))
        print(f"{name}: scored {len(records)}/{len(rows)}", flush=True)
    metrics = summarize(records)
    (target / f"{name}.json").write_text(json.dumps({"metrics": metrics, "records": records}, indent=2) + "\n")
    print(f"{name}: {json.dumps(metrics)}", flush=True)


def merge(target):
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    adapter = PeftModel.from_pretrained(model, target / "adapter", is_trainable=False, torch_device="cpu")
    merged = adapter.merge_and_unload(safe_merge=True)
    merged.save_pretrained(target / "merged", max_shard_size="4GB")
    AutoTokenizer.from_pretrained(target / "adapter").save_pretrained(target / "merged")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "eval-base", "eval-adapter", "merge"])
    parser.add_argument("--target", type=Path, default=Path("work"))
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--initial-adapter", type=Path)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    if args.action == "merge":
        merge(args.target)
        return
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = model_for_gpu()
    if args.action == "train":
        train(model, tokenizer, args.target, args.epochs, args.initial_adapter)
    elif args.action == "eval-base":
        evaluate(model, tokenizer, args.target, "base", args.eval_batch_size)
    else:
        model = PeftModel.from_pretrained(model, args.target / "adapter", is_trainable=False)
        evaluate(model, tokenizer, args.target, "fine_tuned", args.eval_batch_size)


if __name__ == "__main__":
    main()
