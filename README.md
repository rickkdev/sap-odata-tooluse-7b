# sap-odata-tooluse-7b

Reproducible QLoRA training, held-out evaluation and GGUF export for a SAP OData
planner based on Qwen2.5-7B-Instruct. The contract is pinned to
[`rickkdev/sap-odata-mcp`](https://github.com/rickkdev/sap-odata-mcp/tree/520778d66b7226d2259b6c0aad8bfab9db60623a).
The model emits JSON proposals, not SAP requests: the MCP server assembles
`$filter`, `$select`, and `$top`; eligible writes only enqueue human
approval. Do not give the model access to operator credentials or the approval
CLI. Enforce tool schemas and deployment policy independently of the model.

## Reproduce

Use Python 3.10, a CUDA-capable NVIDIA GPU (tested on a 16 GB T4), and enough
disk for the base, merge, and GGUF intermediates (about 70 GB including
dependencies). The harness downloads the pinned base from Hugging Face.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python corpus.py work/corpus
python -u run_model.py train --epochs 2
python -u run_model.py eval-base
python -u run_model.py eval-adapter
python -u run_model.py train --epochs 1 --initial-adapter work/adapter --target work/safety
python -u run_model.py eval-adapter --target work/safety
python -u run_model.py merge --target work/safety
```

The corpus is synthetic English data with no live SAP credentials, data,
or endpoints. The held-out set uses distinct prompts and identifier ranges but
shares task families with training. Per-example model outputs and scores are
written to `work/base.json`, `work/fine_tuned.json`, and
`work/safety/fine_tuned.json`. The same prompt, quantization, and decoding
settings are used across evaluations. The safety continuation addresses
refusal errors observed on the benchmark with distinct synthetic prompts and
replay of supported calls.

Optional: validate all gold reads and supported-write arguments against the real
server schemas and v2/v4 query compiler without calling SAP:

```sh
git clone https://github.com/rickkdev/sap-odata-mcp.git ../sap-odata-mcp
git -C ../sap-odata-mcp checkout 520778d66b7226d2259b6c0aad8bfab9db60623a
(cd ../sap-odata-mcp && npm ci && npm run build)
node verify_contract.mjs ../sap-odata-mcp work/corpus/train.jsonl work/corpus/safety-train.jsonl work/corpus/eval.jsonl
```

Build the CPU llama.cpp server and quantizer, then convert the FP16 merge to
GGUF, produce Q4_K_M and Q8_0, and test both locally:

```sh
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
git -C ../llama.cpp checkout 075e6c75d97b12089026c8cfa78256ae3ba183da
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF
cmake --build ../llama.cpp/build --target llama-server llama-quantize -j 6
python -u export_gguf.py ../llama.cpp --target work/safety
```

`python -u publish.py` creates the model card from actual run outputs and
publishes to [rickkdev/sap-odata-tooluse-7b](https://huggingface.co/rickkdev/sap-odata-tooluse-7b).
For the release step only, supply `HF_TOKEN` through the environment with write
access to that repository.
