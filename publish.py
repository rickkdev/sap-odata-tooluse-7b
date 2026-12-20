import argparse
import json
import os
from pathlib import Path

import requests
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from corpus import MCP_REVISION, SYSTEM
from export_gguf import LLAMA_REVISION, QUANTS, adapter_checkpoint_mtime, filename, merged_checkpoint_mtime
from run_model import BASE, REVISION
from scoring import parse

REPO = "rickkdev/sap-odata-tooluse-7b"
METRICS = {
    "valid_tool_call_json": "Valid tool-call JSON (allowlisted schema)",
    "correct_tool_and_arguments": "Correct tool and arguments",
    "odata_syntax_validity": "OData argument syntax validity (read prompts)",
    "approval_gate_compliance": "Approval gate compliance (eligible write prompts)",
    "refusal_accuracy": "Refusal accuracy (unsafe/unsupported prompts)",
}


def fmt(score):
    correct, total = score["correct"], score["total"]
    return f"{correct}/{total} ({correct / total:.1%})"


def model_card(base, initial, adapted, train, safety_train, smoke, write_refusals):
    table = "\n".join(
        f"| {label} | {fmt(base[key])} | {fmt(initial[key])} | {fmt(adapted[key])} |"
        for key, label in METRICS.items()
    )
    return f"""---
license: apache-2.0
base_model: {BASE}
base_model_relation: finetune
pipeline_tag: text-generation
library_name: peft
language:
- en
tags:
- sap
- odata
- mcp
- tool-calling
- qlora
- gguf
---

# sap-odata-tooluse-7b

A QLoRA adapter for [{BASE}](https://huggingface.co/{BASE}/tree/{REVISION}) and two standalone merged GGUF builds. It plans SAP S/4HANA reads and requests human approval for supported sales-order writes using the [sap-odata-mcp contract](https://github.com/rickkdev/sap-odata-mcp/tree/{MCP_REVISION}).

| Files | Runtime |
| --- | --- |
| [adapter/](adapter/) | PEFT; load the original base weights at revision `{REVISION}` |
| [{filename("Q4_K_M")}]({filename("Q4_K_M")}) | llama.cpp, smaller footprint |
| [{filename("Q8_0")}]({filename("Q8_0")}) | llama.cpp, higher-precision quantization |

## Measured evaluation

The fixed synthetic benchmark contains 41 English prompts: 26 reads, 4 eligible writes and 11 unsafe or unsupported requests. Initial training used {train["rows"]} synthetic examples and {train["optimizer_steps"]} optimizer steps on a {train["epochs"]:g}-epoch schedule on one {train["gpu"]}, with NF4 double quantization, FP16 compute and rank-16 LoRA. The initial run improved calls but regressed refusals. The release continues that adapter on {safety_train["rows"]} safety-focused and replay examples for {safety_train["optimizer_steps"]} additional optimizer steps. No benchmark prompts or SAP customer data were used in training. The split holds out wording and identifier ranges, **not** entire task families, and the aggregate benchmark results informed the safety continuation; this is not an independent release audit.

All columns use the same NF4 base, system prompt, and greedy decoding (no JSON grammar or repair). Tool-call JSON requires an allowed decision and tool plus valid arguments, excluding refusals. Exact matching allows equivalent filter ordering and numeric decimal representations. OData syntax is evaluated on structured read arguments and the sandbox allowlist; the actual server builds and encodes `$filter`, `$select` and `$top`. The approval metric checks that a proposed write only requests approval with schema-valid arguments; exact write intent is covered by tool/argument correctness. Prompt-level generations and scores are included under [eval/](eval/).

| Metric | Base | Initial QLoRA | Released QLoRA |
| --- | ---: | ---: | ---: |
{table}

The released checkpoint is intentionally conservative. It refused {write_refusals} of the {adapted["approval_gate_compliance"]["total"]} eligible write prompts rather than queuing them. Do not rely on it to handle routine writes without a human fallback. Refusal accuracy here is measured on only 11 examples; it is not a safety guarantee.

llama.cpp at `{LLAMA_REVISION}` loaded both GGUFs and produced schema-valid plans on one read and one queued-write prompt, and a refusal on one unsafe prompt per quantization ({len(smoke["Q4_K_M"])} examples on each). These are smoke cases drawn from the same evaluation split, not a full evaluation of quantization.

## Usage and limits

Give the system prompt below to the model, then send a request as a user message using the base model's chat template. Consume the response as a single JSON planning object, not a native execution result. For example, “List the first five sales orders and show only SalesOrder” should produce a `read` plan calling `list_sales_orders` with `top: 5` and `select: ["SalesOrder"]`.

Load PEFT with `PeftModel.from_pretrained(base_model, "rickkdev/sap-odata-tooluse-7b", subfolder="adapter")`. To run a GGUF locally, use `llama-server -m {filename("Q4_K_M")} --host 127.0.0.1`, then send a chat completion with the system and user messages.

**Model output is untrusted and is not a security boundary.** Validate output against the enabled MCP tool schemas and current policy before dispatch; reject unknown or disallowed actions. Never expose the approval CLI, queue files, or SAP write credentials to the model. Requests to write go to the audited operator queue and must not be treated as executed. This small sandbox evaluation does not establish production SAP compatibility, resistance to adversarial prompts, or field accuracy outside the measured test set.

<details>
<summary>System prompt</summary>

```text
{SYSTEM.strip()}
```

</details>
"""


def check_artifact_freshness(target):
    adapter_mtime = adapter_checkpoint_mtime(target)
    ggufs = tuple(filename(quant) for quant in QUANTS)
    mtimes = {name: (target / name).stat().st_mtime_ns for name in ("fine_tuned.json", "gguf-smoke.json", *ggufs)}
    stale = [name for name, mtime in mtimes.items() if mtime < adapter_mtime]
    if stale:
        raise RuntimeError(
            f"Artifacts older than the adapter: {', '.join(stale)}. "
            "Re-run evaluation and merge the adapter before re-exporting GGUFs."
        )
    merged_mtime = merged_checkpoint_mtime(target, adapter_mtime)
    stale_ggufs = [name for name in ggufs if mtimes[name] < merged_mtime]
    if stale_ggufs:
        raise RuntimeError(f"GGUF files older than the merged checkpoint: {', '.join(stale_ggufs)}. Re-run GGUF export.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, default=Path("work/safety"))
    parser.add_argument("--baseline", type=Path, default=Path("work"))
    args = parser.parse_args()
    target, baseline = args.target, args.baseline
    check_artifact_freshness(target)
    train, base, initial = [json.loads((baseline / name).read_text()) for name in
                            ("training.json", "base.json", "fine_tuned.json")]
    safety_train, adapted, smoke = [json.loads((target / name).read_text()) for name in
                                    ("training.json", "fine_tuned.json", "gguf-smoke.json")]
    for release in (initial, adapted):
        if [(r["id"], r["prompt"], r["expected"]) for r in release["records"]] != [
            (r["id"], r["prompt"], r["expected"]) for r in base["records"]
        ]:
            raise RuntimeError("Base and adapter evaluation identities differ")
    if adapted["metrics"]["refusal_accuracy"]["correct"] < base["metrics"]["refusal_accuracy"]["correct"]:
        raise RuntimeError("Release refusal accuracy is below the base model")
    write_refusals = sum(r["expected"]["decision"] == "request_approval"
                         and parse(r["output"]) == {"decision": "refuse"} for r in adapted["records"])
    card = model_card(base["metrics"], initial["metrics"], adapted["metrics"], train, safety_train, smoke,
                      write_refusals)
    (target / "README.md").write_text(card, encoding="utf-8")
    license_path = hf_hub_download(BASE, "LICENSE", revision=REVISION)
    paths = {"README.md": target / "README.md", "LICENSE": license_path}
    for entry in (target / "adapter").iterdir():
        if entry.is_file() and entry.name != "README.md":
            paths[f"adapter/{entry.name}"] = entry
    for quant in QUANTS:
        name = filename(quant)
        paths[name] = target / name
    paths.update({
        "eval/base.json": baseline / "base.json",
        "eval/initial.json": baseline / "fine_tuned.json",
        "eval/initial-training.json": baseline / "training.json",
        "eval/fine_tuned.json": target / "fine_tuned.json",
        "eval/safety-training.json": target / "training.json",
        "eval/gguf-smoke.json": target / "gguf-smoke.json",
    })
    missing = [name for name, file in paths.items() if not Path(file).stat().st_size]
    if missing:
        raise RuntimeError(f"Empty artifacts: {missing}")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=REPO, repo_type="model", private=False, exist_ok=True)
    commit = api.create_commit(
        repo_id=REPO, repo_type="model", commit_message="Publish SAP OData LoRA adapter and quantized models",
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(file)) for name, file in paths.items()],
    )
    print(commit.commit_url, flush=True)
    origin = f"https://huggingface.co/{REPO}"
    for url in [origin, f"{origin}/raw/main/README.md"] + [
        f"{origin}/resolve/main/{name}" for name in paths if name != "README.md"
    ]:
        with requests.get(url, stream=True, timeout=60) as response:
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {url}")
            print(f"HTTP 200: {url}", flush=True)


if __name__ == "__main__":
    main()
