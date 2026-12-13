# Qwen4-35B-A3B on a single Intel Arc A770 16GB

[Português](README.pt-BR.md)

Settings, scripts and measurements for running Qwen4-35B-A3B as a local coding agent on one Intel Arc A770 16GB, with llama.cpp SYCL on Windows.

**Results in real coding sessions, with a 256k window:**

| Setup | Generation | Context reached |
|---|---:|---:|
| Text only, Q4_K_M | **about 20 t/s**, steady | 225k tokens |
| With vision, Unsloth UD-IQ4_XS, batch 1024 | **about 18 to 19 t/s** | 175k tokens |

Without the setting below, speed fell to 4 t/s at 160k–176k tokens.

The setting is one environment variable that the official llama.cpp SYCL build already has, off by default:

```powershell
$env:GGML_SYCL_SPARSE_FA = "1"
```

This repository does not contain a modified llama.cpp. It uses the official binaries.

## Generation speed by context size

Median speed of each reply during real coding sessions in OpenCode. Replies under 100 tokens are left out.

| Tokens in context | Sparse off | Sparse on, 128k window | Sparse on, 256k window |
|---|---:|---:|---:|
| 16k–32k | 13.0 t/s | 19.4 t/s | **20.3 t/s** (2 replies) |
| 32k–48k | 9.7 t/s | 19.0 t/s | **21.0 t/s** |
| 48k–64k | no data | 19.3 t/s | **20.6 t/s** |
| 64k–80k | 7.1 t/s | 19.4 t/s | **20.6 t/s** |
| 80k–96k | 6.6 t/s (1 reply) | 18.8 t/s | **20.4 t/s** |
| 96k–112k | no data | 18.7 t/s | **20.3 t/s** |
| 112k–128k | 5.0 t/s | not reached | **20.7 t/s** |
| 128k–144k | 4.6 t/s | – | **20.2 t/s** |
| 144k–160k | 4.3 t/s | – | **20.1 t/s** (4 replies) |
| 160k–176k | 4.0 t/s | – | **20.3 t/s** |
| 176k–192k | no data | – | **19.7 t/s** |
| 192k–208k | no data | – | **19.9 t/s** |
| 208k–225k | no data | – | **19.4 to 19.9 t/s** (3 replies) |

All columns are Q4_K_M, text only. The 256k column has 150 replies from one session, with 22 MoE layers on the CPU and the monitors on the integrated GPU.

![llama-server log at about 48k tokens, generating at 18 to 19 tokens per second](docs/server-log.png)

### How to read these numbers

- These are real work sessions on one machine, not a controlled benchmark. The prompts were different in each case.
- Most "off" replies come from a 256k window with 26 MoE layers on the CPU. The "on" replies come from setups with 22. In the 16k–32k range I have "off" replies from both setups, and both gave about 13 t/s, so the window does not explain the difference.
- **Output quality has not been measured.** The model card says Qwen4 was built with sparse attention and a budget of 2,048 tokens, and the GGUF carries the same number (`attention.indexer.top_k = 2048`). So this option probably runs the model the way it was trained. I have not confirmed that in the llama.cpp code or with a quality test.

One row per reply is in [`results/`](results). To produce the same table from your own OpenCode history, use [`scripts/opencode_speed.py`](scripts/opencode_speed.py).

## Current setup: smaller model, more layers on the GPU, batch 1024

Vision takes about 0.9 GB of VRAM, which pushed three MoE layers back to the CPU and cost about 2 t/s. Three changes, each making room for the next, made prompt reading much faster without slowing generation further:

1. **A lighter quantization.** I replaced Q4_K_M with Unsloth's [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Its MoE layers weigh 10% less (16.6 against 18.6 GiB), while the other layers keep more precision than in the Q4_K_M I was using.
2. **One more layer on the GPU.** With smaller layers (416 MiB each), 24 stay on the CPU instead of 25, and VRAM use still drops slightly.
3. **A larger physical batch.** The free VRAM went to `-ub 1024`. In prompt processing, the layers kept in RAM appear to be sent to the GPU once per batch, so larger batches mean fewer transfers.

| 256k window, vision, sparse attention on | Q4_K_M, batch 512 | UD-IQ4_XS, batch 1024 |
|---|---:|---:|
| MoE layers on the CPU | 25 | **24** |
| Prompt processing, average over the first 126k tokens | 219 t/s | **329 t/s** |
| Prompt processing, full session | 218 t/s (127k tokens) | **298 t/s** (173k tokens) |
| Generation at 160k–176k tokens | 17.9 t/s (16 replies) | 18.1 t/s (1 reply) |

Most of the gain in prompt processing comes from the batch. Generation is practically the same. With 23 layers on the CPU and batch 512, UD-IQ4_XS generated at 18.8 t/s (1 reply at 172k tokens), so the larger batch costs little.

The two generation results with UD-IQ4_XS are single replies, and I have not compared the quality of the two files.

![llama-server log with the Unsloth model at 173k tokens, reading at 298 and generating at about 18 tokens per second](docs/server-log-unsloth.png)

### Choosing the batch size

Same 29k-token prompt, Q4_K_M, 256k window, vision:

| `-ub` | MoE layers on the CPU | Prompt processing | Generation | VRAM |
|---:|---:|---:|---:|---:|
| 512 | 25 | 240 t/s | 19.9 t/s | 14,897 MB |
| **1024** | **25** | **375 t/s** | **20.1 t/s** | **15,546 MB** |
| 2048 | 25 | 103 t/s | 18.4 t/s | 16,257 MB, over the limit |
| 2048 | 28 | 521 t/s | 19.0 t/s | 15,255 MB |

In my session the agent read 197k new tokens and wrote 192k, so generation matters more and 1024 is the best balance. If your work is mostly reading, 2048 with more layers on the CPU may pay off.

## Keep the PC quiet while it works

More than half of the MoE layers run on the CPU and system RAM, so other programs slow generation down. In the same vision session, with the same settings:

| Time since the start | Context | Generation |
|---|---:|---:|
| 0 to 1h26 | 128k–208k | **18.3 t/s** (68 replies) |
| 1h26 to 3h26 | 46k–225k | 12.8 t/s (48 replies) |
| after 3h26 | 151k–169k | 7.6 t/s (5 replies) |

Speed stayed low even after the conversation was compacted to 46k tokens, so context size was not the reason. During that time the PC was also running a game, an Android emulator and another agent that rendered a 3D game on the integrated GPU, which shares the same RAM. I did not isolate the effect of each one.

This also misled me once: I first blamed batch 1024 for a drop to 13 t/s. In a later run with the PC quiet, it held about 18 t/s with a longer context.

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

These were the first replies after the change; the table at the top shows the rest of that session. Changing the cables without restarting freed only about 150 MiB, because open programs stayed on the A770.

![llama-server log with a 256k window, generating at about 22 tokens per second](docs/server-log-256k.png)

## Hardware and software

| | |
|---|---|
| GPU | Intel Arc A770 16GB, driver 32.0.101.9261, Resizable BAR on |
| CPU | Intel Core i7-14700 |
| RAM | 64 GB DDR4-3200, dual channel |
| System | Windows 11 |
| llama.cpp | official `win-sycl-x64` build, b13171 |
| Models | `Qwen4-35B-A3B-Q4_K_M.gguf` (36.1 GB), from lmstudio-community<br>`Qwen4-35B-A3B-UD-IQ4_XS` (32.0 GB in two files), from [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

## How to run

1. Download the `win-sycl-x64` build from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and extract it.
2. Download the model. For the current setup, get both UD-IQ4_XS files and `mmproj-BF16.gguf` from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), in the same folder.
3. Turn on Resizable BAR in the BIOS.
4. Start the server:

```powershell
# 256k, vision, batch 1024 (current setup)
.\scripts\start-qwen4-35b.ps1 -LlamaDir C:\llama-sycl -Model C:\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -Mmproj C:\models\mmproj-BF16.gguf -Context 262144 -NCpuMoe 24 -UBatch 1024

# 128k, text only
.\scripts\start-qwen4-35b.ps1 -LlamaDir C:\llama-sycl -Model C:\models\Qwen4-35B-A3B-Q4_K_M.gguf
```

`-NCpuMoe 24` assumes the A770 is empty, with about 16.2 GB free. If other programs use it, raise that number.

The OpenAI-compatible API is then at `http://127.0.0.1:8080/v1`.

| Option | What it does |
|---|---|
| `-Context 262144` | 256k window. Also accepts 32768. Default is 131072 |
| `-Mmproj <file>` | loads the vision projector |
| `-NCpuMoe <n>` | sets the number of MoE layers on the CPU by hand |
| `-UBatch <n>` | 512 (default), 1024 or 2048. Larger values read prompts faster and use more VRAM |
| `-NoSparse` | turns sparse attention off, so you can compare |
| `-DryRun` | prints the command without starting anything |

This script is a generic version of the launchers I use, with the same server settings. I have only checked its syntax so far, not run it. My vision tests used the `mmproj` from lmstudio-community.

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

With the 256k window and sparse attention on, MTP was still slower on SYCL: 9.5 t/s against 19.9, at 29k tokens.

### Vulkan

Vulkan with MTP was the fastest setup with short contexts, but I could not trust it with long ones. Same build (b13171), Q4_K_M:

| Vulkan setup | Short prompt | 29k tokens | Output at 29k |
|---|---:|---:|---|
| KV `q8_0`, no MTP | 23.6 t/s | 21.5 t/s | **garbage** (`33333...`) |
| KV `q8_0`, MTP | 27.9 t/s | 10.4 t/s | **garbage** (`33333...`) |
| KV `f16`, MTP, 128k window | **31.7 t/s** | **27.2 t/s** | normal |

With KV `f16`, MTP and vision, generation fell to 12 t/s at 124k tokens. I stopped it after almost 900 tokens without a single line break, which suggests garbage there too, but I did not see the text.

## Using it with OpenCode

- **Raise the timeout.** A long prompt takes minutes to process. With the default timeout, OpenCode stopped with `Timed out waiting for response headers`.
- **Turn off MCP servers you do not need.** Their tool definitions took my first prompt from 13k to 63k tokens, and prompt processing from 57 s to 293 s.

- **Say whether the model accepts images.** OpenCode assumes that custom models do. Mine opened a screenshot on a server without `mmproj`, and every later request in that session failed because the image stayed in the history. Loading the vision projector fixed it.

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
          "attachment": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 262144, "output": 16384 }
        }
      }
    }
  }
}
```

## Still to test

- Output quality: sparse attention on and off, and UD-IQ4_XS against Q4_K_M
- More replies with UD-IQ4_XS and batch 1024 at long context
- Vulkan with MTP at long context, in newer llama.cpp builds
- Other Arc cards

If you have an Arc card, open an issue with your numbers, card, driver and llama.cpp build.

## References

- [llama.cpp SYCL documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md)
- [kairo-local/b70-qwen4](https://github.com/kairo-local/b70-qwen4): where I found `GGML_SYCL_SPARSE_FA`, tested there on an Arc B70

## License

[MIT](LICENSE) for the scripts and text in this repository. llama.cpp and the model have their own licenses.
