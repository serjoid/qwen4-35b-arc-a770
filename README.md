# Qwen4-35B-A3B on a single Intel Arc A770 16GB

[Português](README.pt-BR.md)

Settings, scripts and measurements for running Qwen4-35B-A3B (Q4_K_M) as a local coding agent on one Intel Arc A770 16GB, with llama.cpp SYCL on Windows.

**Result:** about 19 tokens/s of generation in a 128k context window, steady from 16k up to the 112k tokens reached so far. Without the setting below, speed fell to about 5 t/s at 112k–128k.

With a 256k window, the first replies ran at about 21 t/s after freeing the card from the monitors and open programs ([details](#free-the-card-plug-the-monitors-into-the-integrated-gpu)).

The setting is one environment variable that the official llama.cpp SYCL build already has, off by default:

```powershell
$env:GGML_SYCL_SPARSE_FA = "1"
```

This repository does not contain a modified llama.cpp. It uses the official binaries.

## Generation speed by context size

Median speed of each reply during real coding sessions in OpenCode. Replies under 100 tokens are left out.

| Tokens in context | Sparse attention off | Sparse attention on |
|---|---:|---:|
| 16k–32k | 13.0 t/s | **19.4 t/s** |
| 32k–48k | 9.7 t/s | **19.0 t/s** |
| 48k–64k | no data | **19.3 t/s** |
| 64k–80k | 7.1 t/s | **19.4 t/s** |
| 80k–96k | 6.6 t/s (1 reply) | **18.8 t/s** |
| 96k–112k | no data | **18.7 t/s** |
| 112k–128k | 5.0 t/s | not reached yet |
| 128k–144k | 4.6 t/s | not tested |
| 144k–160k | 4.3 t/s | not tested |
| 160k–176k | 4.0 t/s | not tested |

Prompt processing stayed at roughly 180–240 t/s in both cases.

![llama-server log at about 48k tokens, generating at 18 to 19 tokens per second](docs/server-log.png)

### How to read these numbers

- These are real work sessions on one machine, not a controlled benchmark. The prompts were different in each case.
- Most "off" replies come from a 256k window with 26 MoE layers on the CPU. The "on" replies in the first table come from a 128k window with 22. In the 16k–32k range I have "off" replies from both setups, and both gave about 13 t/s, so the window does not explain the difference.
- **Output quality has not been measured.** The llama.cpp documentation does not say whether sparse attention changes the result. The agent kept working normally in my sessions, but that is not a quality test.

One row per reply is in [`results/`](results). To produce the same table from your own OpenCode history, use [`scripts/opencode_speed.py`](scripts/opencode_speed.py).

## Free the card: plug the monitors into the integrated GPU

Windows and open programs were using about 1.5 GB of the A770. I made sure both monitors were plugged into the motherboard, which uses the UHD 770, and restarted the PC. That left room for four more MoE layers on the A770.

| 256k window, sparse attention on | Before | After, with a restart |
|---|---:|---:|
| Free VRAM before loading | 14,681 MiB | **16,246 MiB** |
| MoE layers on the CPU | 26 | **22** |
| VRAM in use with the model loaded | not recorded | 15,240 MB |
| Generation, up to 16k tokens | 17.7 t/s (4 replies) | **21.8 t/s** (1 reply) |
| Generation, 16k–32k tokens | 18.3 t/s (3 replies) | **20.3 t/s** (2 replies) |
| Prompt processing | about 200 t/s | **about 260 t/s** |

This is still a small sample, and the longest context here is 36k tokens. Changing the cables without restarting freed only about 150 MiB, because open programs stayed on the A770.

![llama-server log with a 256k window, generating at about 22 tokens per second](docs/server-log-256k.png)

## Hardware and software

| | |
|---|---|
| GPU | Intel Arc A770 16GB, driver 32.0.101.9261, Resizable BAR on |
| CPU | Intel Core i7-14700 |
| RAM | 64 GB DDR4-3200, dual channel |
| System | Windows 11 |
| llama.cpp | official `win-sycl-x64` build, b13171 |
| Model | `Qwen4-35B-A3B-Q4_K_M.gguf` (33.6 GB), from lmstudio-community |

## How to run

1. Download the `win-sycl-x64` build from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and extract it.
2. Download the Q4_K_M GGUF of Qwen4-35B-A3B.
3. Turn on Resizable BAR in the BIOS.
4. Start the server:

```powershell
.\scripts\start-qwen4-35b.ps1 -LlamaDir C:\llama-sycl -Model C:\models\Qwen4-35B-A3B-Q4_K_M.gguf
```

The OpenAI-compatible API is then at `http://127.0.0.1:8080/v1`.

| Option | What it does |
|---|---|
| `-Context 262144` | 256k window. Also accepts 32768. Default is 131072 |
| `-Mmproj <file>` | loads the vision projector |
| `-NCpuMoe <n>` | sets the number of MoE layers on the CPU by hand |
| `-NoSparse` | turns sparse attention off, so you can compare |
| `-DryRun` | prints the command without starting anything |

This script is a generic version of the launchers I use, with the same server settings. I have only checked its syntax so far, not run it. Sparse attention with vision has not been tested yet.

If Windows blocks the script, run it with `powershell -ExecutionPolicy Bypass -File scripts\start-qwen4-35b.ps1 ...`.

## What each setting does

**`--n-cpu-moe`: split the model between GPU and CPU.** The model does not fit in 16 GB. This keeps attention and the KV cache on the GPU and leaves the experts of some layers in RAM. Going over the VRAM limit is worse than using the CPU a little more, because Windows starts paging VRAM without any warning.

| Window | `--n-cpu-moe` | VRAM in use | Short-prompt speed, sparse off |
|---|---:|---:|---:|
| 32k | 18 | 14.5 GB | 25.1 t/s |
| 128k | 22 | 14.2 GB | 23.3 t/s |
| 256k | 26 | 14.4 GB | 21.5 t/s |

These values assume about 14.7 GB of free VRAM. With less, the script moves more layers to the CPU. With more, it moves layers back to the GPU: with the card empty, 22 at 256k and 18 at 128k. I have not run the 128k value yet.

**`GGML_SYCL_ENABLE_GRAPH=1`.** Generation went from 39.9 to 47.7 t/s (+19.6%) in `llama-bench` with Qwen3.5-9B.

**`--load-mode none`.** At 256k, generation went from 19.3 to 21.5 t/s and RAM use from 16.5 to 12.6 GB. Part of the speed gain comes from also having one layer less on the CPU (26 instead of 27).

**`-ctk q8_0 -ctv q8_0`.** Keeps the KV cache small: about 1.8 GB at 128k and 3.5 GB at 256k.

**`-t 12 -tb 16`.** The best balance I found on the i7-14700. Try other values on a different CPU.

**`SYCL_CACHE_PERSISTENT=1`.** Stores compiled kernels on disk. Without it, startup took minutes. llama.cpp's documentation advises caution with this option: if you get crashes after updating the binaries, clear the cache.

**`ONEAPI_DEVICE_SELECTOR`.** Hides the integrated GPU, so only the A770 is used.

## What did not help

| Attempt | Prose | Code |
|---|---:|---:|
| No speculative decoding | 24.9 t/s | 24.5 t/s |
| MTP (`draft-mtp`) | 12.0 t/s | 13.5 t/s |
| DFlash (`draft-dflash`) | 8.4 t/s | 10.7 t/s |

Measured with a 32k window and sparse attention off.

## Using it with OpenCode

- **Raise the timeout.** A long prompt takes minutes to process. With the default timeout, OpenCode stopped with `Timed out waiting for response headers`.
- **Turn off MCP servers you do not need.** Their tool definitions took my first prompt from 13k to 63k tokens, and prompt processing from 57 s to 293 s.

Example for `opencode.jsonc`:

```jsonc
{
  "provider": {
    "arc-sycl": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "headerTimeout": 1800000,
        "chunkTimeout": 1800000
      },
      "models": {
        "qwen4-35b-a3b": {
          "limit": { "context": 131072, "output": 16384 }
        }
      }
    }
  }
}
```

## Still to test

- Output quality with sparse attention on and off
- Sparse attention past 112k tokens, and with vision
- The Vulkan build in the same conditions
- Other Arc cards

If you have an Arc card, open an issue with your numbers, card, driver and llama.cpp build.

## References

- [llama.cpp SYCL documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md)
- [kairo-local/b70-qwen4](https://github.com/kairo-local/b70-qwen4): where I found `GGML_SYCL_SPARSE_FA`, tested there on an Arc B70

## License

[MIT](LICENSE) for the scripts and text in this repository. llama.cpp and the model have their own licenses.
