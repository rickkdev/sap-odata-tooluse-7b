import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

from corpus import SYSTEM, dataset
from scoring import score_row

LLAMA_REVISION = "075e6c75d97b12089026c8cfa78256ae3ba183da"
QUANTS = ("Q4_K_M", "Q8_0")


def filename(quant):
    return f"sap-odata-tooluse-7b-{quant}.gguf"


def smoke(server, model, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with log.open("w") as stream, subprocess.Popen(
        [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
         "-c", "2048", "--parallel", "1", "--threads", "8", "--n-gpu-layers", "0", "--no-warmup"],
        stdout=stream, stderr=subprocess.STDOUT,
    ) as process:
        try:
            for _ in range(90):
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited: {log}")
                try:
                    if requests.get(url + "/health", timeout=2).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"llama-server not ready: {log}")
            results = []
            for decision in ("read", "request_approval", "refuse"):
                row = next(item for item in dataset("eval") if item["expected"]["decision"] == decision)
                response = requests.post(url + "/v1/chat/completions", json={
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["prompt"]}],
                    "temperature": 0, "max_tokens": 192,
                }, timeout=180)
                response.raise_for_status()
                raw = response.json()["choices"][0]["message"]["content"]
                scores = score_row(row["expected"], raw)
                metric = {"read": "odata_syntax_validity", "request_approval": "approval_gate_compliance",
                          "refuse": "refusal_accuracy"}[decision]
                results.append(row | {"output": raw, "scores": scores})
                if scores[metric] is not True:
                    raise RuntimeError(f"{model.name}: {decision} smoke case {row['id']} failed: {raw!r}")
            return results
        finally:
            process.terminate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("--target", type=Path, default=Path("work"))
    args = parser.parse_args()
    llama = args.llama_cpp.resolve()
    revision = subprocess.check_output(["git", "-C", str(llama), "rev-parse", "HEAD"], text=True).strip()
    if revision != LLAMA_REVISION:
        raise RuntimeError(f"Expected llama.cpp at {LLAMA_REVISION}; got {revision}")
    target = args.target.resolve()
    converter = llama / "convert_hf_to_gguf.py"
    binary = llama / "build" / "bin"
    fp16 = target / "merged-f16.gguf"
    subprocess.run([sys.executable, str(converter), str(target / "merged"), "--outfile", str(fp16),
                    "--outtype", "f16", "--model-name", "sap-odata-tooluse-7b"], check=True)
    results = {}
    for quant in QUANTS:
        output = target / filename(quant)
        subprocess.run([str(binary / "llama-quantize"), str(fp16), str(output), quant, "8"], check=True)
        results[quant] = smoke(binary / "llama-server", output, target / f"llama-{quant}.log")
        print(f"{quant}: {len(results[quant])} smoke cases passed", flush=True)
    (target / "gguf-smoke.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
