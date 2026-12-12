# Qwen4-35B-A3B em uma única Intel Arc A770 16GB

[English](README.md)

Configuração, scripts e medições para rodar o Qwen4-35B-A3B (Q4_K_M) como agente de código local em uma Intel Arc A770 16GB, com llama.cpp SYCL no Windows.

**Resultado:** cerca de 19 tokens/s de geração numa janela de 128k, estável de 16 mil até os 112 mil tokens alcançados até agora. Sem o ajuste abaixo, a velocidade caía para cerca de 5 t/s entre 112 e 128 mil.

Na janela de 256k, as primeiras respostas ficaram em cerca de 21 t/s depois de liberar a placa dos monitores e programas abertos ([detalhes](#libere-a-placa-ligue-os-monitores-na-gpu-integrada)).

O ajuste é uma variável de ambiente que o build SYCL oficial do llama.cpp já tem, desligada por padrão:

```powershell
$env:GGML_SYCL_SPARSE_FA = "1"
```

Este repositório não traz um llama.cpp modificado. Ele usa os binários oficiais.

## Velocidade de geração por tamanho de contexto

Mediana da velocidade de cada resposta em sessões reais de programação no OpenCode. Respostas com menos de 100 tokens ficaram de fora.

| Tokens no contexto | Atenção esparsa desligada | Atenção esparsa ligada |
|---|---:|---:|
| 16k–32k | 13,0 t/s | **19,4 t/s** |
| 32k–48k | 9,7 t/s | **19,0 t/s** |
| 48k–64k | sem dados | **19,3 t/s** |
| 64k–80k | 7,1 t/s | **19,4 t/s** |
| 80k–96k | 6,6 t/s (1 resposta) | **18,8 t/s** |
| 96k–112k | sem dados | **18,7 t/s** |
| 112k–128k | 5,0 t/s | ainda não alcançado |
| 128k–144k | 4,6 t/s | não testado |
| 144k–160k | 4,3 t/s | não testado |
| 160k–176k | 4,0 t/s | não testado |

A leitura do prompt ficou em torno de 180 a 240 t/s nos dois casos.

![Log do llama-server com cerca de 48 mil tokens, gerando de 18 a 19 tokens por segundo](docs/server-log.png)

### Como ler esses números

- São sessões reais de trabalho em uma máquina, não um benchmark controlado. Os prompts foram diferentes em cada caso.
- A maioria das respostas com a opção desligada vem de uma janela de 256k com 26 camadas MoE na CPU. As com a opção ligada, na primeira tabela, vêm de uma janela de 128k com 22. Na faixa de 16k a 32k há respostas com a opção desligada nas duas configurações, e ambas deram cerca de 13 t/s. Ou seja, a janela não explica a diferença.
- **A qualidade das respostas não foi medida.** A documentação do llama.cpp não diz se a atenção esparsa muda o resultado. O agente seguiu trabalhando normalmente nas minhas sessões, mas isso não é um teste de qualidade.

Os dados de cada resposta estão em [`results/`](results). Para gerar a mesma tabela com o seu histórico do OpenCode, use [`scripts/opencode_speed.py`](scripts/opencode_speed.py).

## Libere a placa: ligue os monitores na GPU integrada

O Windows e os programas abertos usavam cerca de 1,5 GB da A770. Deixei os dois monitores ligados na placa-mãe, que usa a UHD 770, e reiniciei o PC. Isso abriu espaço para mais quatro camadas MoE na A770.

| Janela de 256k, atenção esparsa ligada | Antes | Depois, com o PC reiniciado |
|---|---:|---:|
| VRAM livre antes de carregar | 14.681 MiB | **16.246 MiB** |
| Camadas MoE na CPU | 26 | **22** |
| VRAM em uso com o modelo carregado | não anotado | 15.240 MB |
| Geração, até 16k tokens | 17,7 t/s (4 respostas) | **21,8 t/s** (1 resposta) |
| Geração, 16k a 32k tokens | 18,3 t/s (3 respostas) | **20,3 t/s** (2 respostas) |
| Leitura do prompt | cerca de 200 t/s | **cerca de 260 t/s** |

A amostra ainda é pequena, e o maior contexto aqui é de 36 mil tokens. Trocar os cabos sem reiniciar liberou só uns 150 MiB, porque os programas abertos continuaram na A770.

![Log do llama-server com janela de 256k, gerando a cerca de 22 tokens por segundo](docs/server-log-256k.png)

## Hardware e software

| | |
|---|---|
| GPU | Intel Arc A770 16GB, driver 32.0.101.9261, Resizable BAR ligado |
| CPU | Intel Core i7-14700 |
| RAM | 64 GB DDR4-3200, dual channel |
| Sistema | Windows 11 |
| llama.cpp | build oficial `win-sycl-x64`, b13171 |
| Modelo | `Qwen4-35B-A3B-Q4_K_M.gguf` (33,6 GB), de lmstudio-community |

## Como rodar

1. Baixe o build `win-sycl-x64` nas [releases do llama.cpp](https://github.com/ggml-org/llama.cpp/releases) e extraia.
2. Baixe o GGUF Q4_K_M do Qwen4-35B-A3B.
3. Ligue o Resizable BAR na BIOS.
4. Inicie o servidor:

```powershell
.\scripts\start-qwen4-35b.ps1 -LlamaDir C:\llama-sycl -Model C:\models\Qwen4-35B-A3B-Q4_K_M.gguf
```

A API compatível com OpenAI fica em `http://127.0.0.1:8080/v1`.

| Opção | O que faz |
|---|---|
| `-Context 262144` | janela de 256k. Também aceita 32768. O padrão é 131072 |
| `-Mmproj <arquivo>` | carrega o projetor de visão |
| `-NCpuMoe <n>` | define à mão quantas camadas MoE ficam na CPU |
| `-NoSparse` | desliga a atenção esparsa, para comparar |
| `-DryRun` | mostra o comando sem iniciar nada |

Este script é uma versão genérica dos atalhos que uso, com os mesmos ajustes do servidor. Até agora só conferi a sintaxe dele, sem executá-lo. A atenção esparsa com visão ainda não foi testada.

Se o Windows bloquear o script, rode com `powershell -ExecutionPolicy Bypass -File scripts\start-qwen4-35b.ps1 ...`.

## O que cada ajuste faz

**`--n-cpu-moe`: divide o modelo entre GPU e CPU.** O modelo não cabe em 16 GB. Esta opção mantém a atenção e o cache KV na GPU e deixa os especialistas de algumas camadas na RAM. Passar do limite da VRAM é pior do que usar um pouco mais a CPU, porque o Windows começa a paginar a VRAM sem avisar.

| Janela | `--n-cpu-moe` | VRAM em uso | Velocidade com prompt curto, esparsa desligada |
|---|---:|---:|---:|
| 32k | 18 | 14,5 GB | 25,1 t/s |
| 128k | 22 | 14,2 GB | 23,3 t/s |
| 256k | 26 | 14,4 GB | 21,5 t/s |

Os valores supõem cerca de 14,7 GB de VRAM livre. Com menos, o script manda mais camadas para a CPU. Com mais, traz camadas de volta para a GPU: com a placa vazia, 22 em 256k e 18 em 128k. O valor de 128k eu ainda não executei.

**`GGML_SYCL_ENABLE_GRAPH=1`.** A geração foi de 39,9 para 47,7 t/s (+19,6%) no `llama-bench` com o Qwen3.5-9B.

**`--load-mode none`.** Em 256k, a geração foi de 19,3 para 21,5 t/s e o uso de RAM, de 16,5 para 12,6 GB. Parte do ganho de velocidade vem de ter também uma camada a menos na CPU (26 em vez de 27).

**`-ctk q8_0 -ctv q8_0`.** Mantém o cache KV pequeno: cerca de 1,8 GB em 128k e 3,5 GB em 256k.

**`-t 12 -tb 16`.** O melhor equilíbrio que encontrei no i7-14700. Em outra CPU, teste outros valores.

**`SYCL_CACHE_PERSISTENT=1`.** Guarda em disco os kernels compilados. Sem isso, a inicialização levava minutos. A documentação do llama.cpp pede cautela com esta opção: se houver travamentos depois de atualizar os binários, limpe o cache.

**`ONEAPI_DEVICE_SELECTOR`.** Esconde a GPU integrada, para usar só a A770.

## O que não ajudou

| Tentativa | Texto | Código |
|---|---:|---:|
| Sem decodificação especulativa | 24,9 t/s | 24,5 t/s |
| MTP (`draft-mtp`) | 12,0 t/s | 13,5 t/s |
| DFlash (`draft-dflash`) | 8,4 t/s | 10,7 t/s |

Medido com janela de 32k e atenção esparsa desligada.

## Uso com o OpenCode

- **Aumente o tempo limite.** Um prompt longo leva minutos para ser lido. Com o limite padrão, o OpenCode parava com `Timed out waiting for response headers`.
- **Desligue os servidores MCP que não usa.** As definições das ferramentas levaram meu primeiro prompt de 13 mil para 63 mil tokens, e a leitura dele de 57 s para 293 s.

Exemplo para o `opencode.jsonc`:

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

## Falta testar

- Qualidade das respostas com a atenção esparsa ligada e desligada
- Atenção esparsa acima de 112 mil tokens e com visão
- O build Vulkan nas mesmas condições
- Outras placas Arc

Se você tem uma Arc, abra uma issue com seus números, placa, driver e build do llama.cpp.

## Referências

- [Documentação SYCL do llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md)
- [kairo-local/b70-qwen4](https://github.com/kairo-local/b70-qwen4): onde encontrei a `GGML_SYCL_SPARSE_FA`, testada lá em uma Arc B70

## Licença

[MIT](LICENSE) para os scripts e textos deste repositório. O llama.cpp e o modelo têm licenças próprias.
