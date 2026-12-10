# ENV: versions that worked (2026-11-25)

| Item | Value |
|---|---|
| GPU / driver | NVIDIA GeForce RTX 5070 Ti, 16,303 MiB; Windows driver 621.24 |
| Host | Windows 11 Pro 10.0.26300; Ryzen 9 3900X; 47.9 GB RAM |
| Linux | WSL 3.0.5.0, Ubuntu 26.04.1 LTS, kernel 6.18.58.1; 23 GB RAM visible to WSL |
| Environment | `~/envs/btc` in Ubuntu (made with uv 0.13.10, in `~/.local/bin`) |
| Python | 3.11.18 |
| PyTorch | 2.15.0+cu132 (CUDA 13.2); `get_device_capability()` = (12, 0) |
| triton / C compiler | 3.9.0 / ziglang 0.17.1 (no gcc installed) |
| numpy, pandas, scikit-learn | 2.4.6, 3.1.1, 1.9.1 |
| datasets, transformers, tokenizers | 5.2.0, 5.24.1, 0.23.3 |
| huggingface-hub, safetensors, tiktoken | 2.4.0, 0.8.0, 0.14.0 |
| matplotlib, tqdm, wandb, pyyaml | 3.11.2, 4.70.1, 0.31.2, 6.0.4 |

## How to run (inside Ubuntu)

```bash
cd "/mnt/c/MAIN WORKS/RESEARCH WORKS/LLM+IJEPA"
source ~/envs/btc/bin/activate
export CC=$HOME/envs/btc/bin/zigcc     # needed by torch.compile; a gcc install would replace this
python -m tests.smoke
```

Install command for PyTorch: `uv pip install --index https://download.pytorch.org/whl/cu132
--default-index https://pypi.org/simple "torch==2.15.0+cu132"`. Set `UV_HTTP_TIMEOUT=600`; the 30 s
default timed out. Native Windows does not work: Smart App Control blocks unsigned Python libraries.
Do not install a Linux NVIDIA driver in Ubuntu.

## Checks

| Check | Result |
|---|---|
| bf16 matmul on the GPU | passed |
| `torch.compile` with zigcc | passed, also inside `train.py` |
| `python -m tests.smoke` | passed |
| `train.py`, 120 steps, six arms | passed, no NaNs; killed run resumed to identical results |
| `Qwen/Qwen3.5-4B-Base` @ `1001bb4d` | loads (`Qwen3_5ForCausalLM`, 4.21 B parameters); peak 8.76 GiB; stored in `~/btc-data/hf` |

## Speed: one full training step, context 1024, random tokens, bf16, compile on

| Size | Batch | A0 tokens/s | A4 tokens/s | Peak VRAM (A4) |
|---|---|---|---|---|
| S | 16 | 151,433 | 139,273 | 11.8 GiB |
| M | 12 | 96,603 | 87,239 | 11.1 GiB |
| M | 16 | 47,853 | 40,161 | 14.3 GiB, too much: likely spills to system memory |
| L | 8 | 69,008 | 61,228 | 9.3 GiB |

Compile is not always faster here: about +2% to +5%, and -13% at the M batch-16 case.
Qwen entropy pass, batch 1, 1,024 tokens: 1,664 to 3,416 tokens/s, measured while other jobs were
running, so treat as a rough range.
