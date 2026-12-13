# Qwen4-35B-A3B em uma única Intel Arc A770 16GB

[English](README.md)

Configuração, scripts e medições para rodar o Qwen4-35B-A3B como agente de código local em uma Intel Arc A770 16GB, com llama.cpp SYCL no Windows.

**Resultados em sessões reais de programação, com janela de 256k:**

| Configuração | Geração | Contexto alcançado |
|---|---:|---:|
| Só texto, Q4_K_M | **cerca de 20 t/s**, estável | 225 mil tokens |
| Com visão, Unsloth UD-IQ4_XS, batch 1024 | **cerca de 18 a 19 t/s** | 175 mil tokens |

Sem o ajuste abaixo, a velocidade caía para 4 t/s entre 160 e 176 mil tokens.

O ajuste é uma variável de ambiente que o build SYCL oficial do llama.cpp já tem, desligada por padrão:

```powershell
$env:GGML_SYCL_SPARSE_FA = "1"
```

Este repositório não traz um llama.cpp modificado. Ele usa os binários oficiais.

## Velocidade de geração por tamanho de contexto

Mediana da velocidade de cada resposta em sessões reais de programação no OpenCode. Respostas com menos de 100 tokens ficaram de fora.

| Tokens no contexto | Esparsa desligada | Esparsa ligada, janela de 128k | Esparsa ligada, janela de 256k |
|---|---:|---:|---:|
| 16k–32k | 13,0 t/s | 19,4 t/s | **20,3 t/s** (2 respostas) |
| 32k–48k | 9,7 t/s | 19,0 t/s | **21,0 t/s** |
| 48k–64k | sem dados | 19,3 t/s | **20,6 t/s** |
| 64k–80k | 7,1 t/s | 19,4 t/s | **20,6 t/s** |
| 80k–96k | 6,6 t/s (1 resposta) | 18,8 t/s | **20,4 t/s** |
| 96k–112k | sem dados | 18,7 t/s | **20,3 t/s** |
| 112k–128k | 5,0 t/s | não alcançado | **20,7 t/s** |
| 128k–144k | 4,6 t/s | – | **20,2 t/s** |
| 144k–160k | 4,3 t/s | – | **20,1 t/s** (4 respostas) |
| 160k–176k | 4,0 t/s | – | **20,3 t/s** |
| 176k–192k | sem dados | – | **19,7 t/s** |
| 192k–208k | sem dados | – | **19,9 t/s** |
| 208k–225k | sem dados | – | **19,4 a 19,9 t/s** (3 respostas) |

Todas as colunas são do Q4_K_M, só com texto. A coluna de 256k tem 150 respostas de uma sessão, com 22 camadas MoE na CPU e os monitores na GPU integrada.

![Log do llama-server com cerca de 48 mil tokens, gerando de 18 a 19 tokens por segundo](docs/server-log.png)

### Como ler esses números

- São sessões reais de trabalho em uma máquina, não um benchmark controlado. Os prompts foram diferentes em cada caso.
- A maioria das respostas com a opção desligada vem de uma janela de 256k com 26 camadas MoE na CPU. As com a opção ligada vêm de configurações com 22. Na faixa de 16k a 32k há respostas com a opção desligada nas duas configurações, e ambas deram cerca de 13 t/s. Ou seja, a janela não explica a diferença.
- **A qualidade das respostas não foi medida.** A página do modelo diz que o Qwen4 foi criado com atenção esparsa e um limite de 2.048 tokens, e o GGUF traz o mesmo número (`attention.indexer.top_k = 2048`). Então esta opção provavelmente roda o modelo como ele foi treinado. Não confirmei isso no código do llama.cpp nem com um teste de qualidade.

Os dados de cada resposta estão em [`results/`](results). Para gerar a mesma tabela com o seu histórico do OpenCode, use [`scripts/opencode_speed.py`](scripts/opencode_speed.py).

## Configuração atual: modelo menor, mais camadas na GPU e batch 1024

A visão ocupa cerca de 0,9 GB de VRAM. Isso empurrou três camadas MoE de volta para a CPU e custou uns 2 t/s. Três mudanças, cada uma abrindo espaço para a seguinte, deixaram a leitura do prompt bem mais rápida sem piorar ainda mais a geração:

1. **Uma quantização mais leve.** Troquei o Q4_K_M pelo [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) da Unsloth. As camadas MoE pesam 10% menos (16,6 contra 18,6 GiB), enquanto as outras camadas mantêm mais precisão do que no Q4_K_M que eu usava.
2. **Mais uma camada na GPU.** Com camadas menores (416 MiB cada), ficam 24 na CPU em vez de 25, e o uso de VRAM ainda cai um pouco.
3. **Um batch físico maior.** A VRAM que sobrou foi para o `-ub 1024`. Na leitura do prompt, as camadas que ficam na RAM parecem ser enviadas à GPU uma vez por batch, então batches maiores significam menos transferências.

| Janela de 256k, visão, atenção esparsa ligada | Q4_K_M, batch 512 | UD-IQ4_XS, batch 1024 |
|---|---:|---:|
| Camadas MoE na CPU | 25 | **24** |
| Leitura do prompt, média nos primeiros 126 mil tokens | 219 t/s | **329 t/s** |
| Leitura do prompt, sessão inteira | 218 t/s (127 mil tokens) | **298 t/s** (173 mil tokens) |
| Geração entre 160 e 176 mil tokens | 17,9 t/s (16 respostas) | 18,1 t/s (1 resposta) |

A maior parte do ganho na leitura vem do batch. A geração ficou praticamente igual. Com 23 camadas na CPU e batch 512, o UD-IQ4_XS gerou a 18,8 t/s (1 resposta, com 172 mil tokens), então o batch maior custa pouco.

Os dois resultados de geração com o UD-IQ4_XS são de uma resposta cada, e não comparei a qualidade dos dois arquivos.

![Log do llama-server com o modelo da Unsloth em 173 mil tokens, lendo a 298 e gerando a cerca de 18 tokens por segundo](docs/server-log-unsloth.png)

### Como escolher o tamanho do batch

Mesmo prompt de 29 mil tokens, Q4_K_M, janela de 256k, visão:

| `-ub` | Camadas MoE na CPU | Leitura do prompt | Geração | VRAM |
|---:|---:|---:|---:|---:|
| 512 | 25 | 240 t/s | 19,9 t/s | 14.897 MB |
| **1024** | **25** | **375 t/s** | **20,1 t/s** | **15.546 MB** |
| 2048 | 25 | 103 t/s | 18,4 t/s | 16.257 MB, acima do limite |
| 2048 | 28 | 521 t/s | 19,0 t/s | 15.255 MB |

Na minha sessão, o agente leu 197 mil tokens novos e escreveu 192 mil. Por isso a geração pesa mais, e 1024 é o melhor equilíbrio. Se o seu uso for principalmente leitura, 2048 com mais camadas na CPU pode compensar.

## Deixe o PC tranquilo enquanto ele trabalha

Mais da metade das camadas MoE roda na CPU e na RAM, então outros programas deixam a geração mais lenta. Na mesma sessão com visão, com os mesmos ajustes:

| Tempo desde o início | Contexto | Geração |
|---|---:|---:|
| 0 a 1h26 | 128k–208k | **18,3 t/s** (68 respostas) |
| 1h26 a 3h26 | 46k–225k | 12,8 t/s (48 respostas) |
| depois de 3h26 | 151k–169k | 7,6 t/s (5 respostas) |

A velocidade continuou baixa mesmo depois que a conversa foi compactada para 46 mil tokens, então o motivo não era o tamanho do contexto. Nesse período, o PC também rodava um jogo, um emulador Android e outro agente, que renderizava um jogo 3D na GPU integrada, que usa a mesma RAM. Não isolei o efeito de cada um.

Isso também me enganou uma vez: primeiro culpei o batch 1024 por uma queda para 13 t/s. Em outra execução, com o PC tranquilo, ele manteve cerca de 18 t/s com um contexto maior.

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

Estas foram as primeiras respostas depois da mudança; a tabela do início mostra o resto dessa sessão. Trocar os cabos sem reiniciar liberou só uns 150 MiB, porque os programas abertos continuaram na A770.

![Log do llama-server com janela de 256k, gerando a cerca de 22 tokens por segundo](docs/server-log-256k.png)

## Hardware e software

| | |
|---|---|
| GPU | Intel Arc A770 16GB, driver 32.0.101.9261, Resizable BAR ligado |
| CPU | Intel Core i7-14700 |
| RAM | 64 GB DDR4-3200, dual channel |
| Sistema | Windows 11 |
| llama.cpp | build oficial `win-sycl-x64`, b13171 |
| Modelos | `Qwen4-35B-A3B-Q4_K_M.gguf` (36,1 GB), de lmstudio-community<br>`Qwen4-35B-A3B-UD-IQ4_XS` (32,0 GB em dois arquivos), da [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

## Como rodar

1. Baixe o build `win-sycl-x64` nas [releases do llama.cpp](https://github.com/ggml-org/llama.cpp/releases) e extraia.
2. Baixe o modelo. Para a configuração atual, pegue os dois arquivos UD-IQ4_XS e o `mmproj-BF16.gguf` da [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), na mesma pasta.
3. Ligue o Resizable BAR na BIOS.
4. Inicie o servidor:

```powershell
# 256k, visão, batch 1024 (configuração atual)
.\scripts\start-qwen4-35b.ps1 -LlamaDir C:\llama-sycl -Model C:\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -Mmproj C:\models\mmproj-BF16.gguf -Context 262144 -NCpuMoe 24 -UBatch 1024

# 128k, só texto
.\scripts\start-qwen4-35b.ps1 -LlamaDir C:\llama-sycl -Model C:\models\Qwen4-35B-A3B-Q4_K_M.gguf
```

O `-NCpuMoe 24` supõe a A770 vazia, com cerca de 16,2 GB livres. Se outros programas usarem a placa, aumente esse número.

A API compatível com OpenAI fica em `http://127.0.0.1:8080/v1`.

| Opção | O que faz |
|---|---|
| `-Context 262144` | janela de 256k. Também aceita 32768. O padrão é 131072 |
| `-Mmproj <arquivo>` | carrega o projetor de visão |
| `-NCpuMoe <n>` | define à mão quantas camadas MoE ficam na CPU |
| `-UBatch <n>` | 512 (padrão), 1024 ou 2048. Valores maiores leem o prompt mais rápido e usam mais VRAM |
| `-NoSparse` | desliga a atenção esparsa, para comparar |
| `-DryRun` | mostra o comando sem iniciar nada |

Este script é uma versão genérica dos atalhos que uso, com os mesmos ajustes do servidor. Até agora só conferi a sintaxe dele, sem executá-lo. Meus testes com visão usaram o `mmproj` de lmstudio-community.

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

Com a janela de 256k e a atenção esparsa ligada, o MTP continuou mais lento no SYCL: 9,5 t/s contra 19,9, com 29 mil tokens.

### Vulkan

O Vulkan com MTP foi a configuração mais rápida com contexto curto, mas não deu para confiar nele com contexto longo. Mesmo build (b13171), Q4_K_M:

| Configuração no Vulkan | Prompt curto | 29 mil tokens | Resposta com 29 mil |
|---|---:|---:|---|
| KV `q8_0`, sem MTP | 23,6 t/s | 21,5 t/s | **lixo** (`33333...`) |
| KV `q8_0`, com MTP | 27,9 t/s | 10,4 t/s | **lixo** (`33333...`) |
| KV `f16`, com MTP, janela de 128k | **31,7 t/s** | **27,2 t/s** | normal |

Com KV `f16`, MTP e visão, a geração caiu para 12 t/s com 124 mil tokens. Parei depois de quase 900 tokens sem nenhuma quebra de linha, o que sugere lixo ali também, mas não cheguei a ver o texto.

## Uso com o OpenCode

- **Aumente o tempo limite.** Um prompt longo leva minutos para ser lido. Com o limite padrão, o OpenCode parava com `Timed out waiting for response headers`.
- **Desligue os servidores MCP que não usa.** As definições das ferramentas levaram meu primeiro prompt de 13 mil para 63 mil tokens, e a leitura dele de 57 s para 293 s.

- **Informe se o modelo aceita imagens.** O OpenCode supõe que modelos personalizados aceitam. O meu abriu uma captura de tela em um servidor sem `mmproj`, e todos os pedidos seguintes daquela sessão falharam, porque a imagem ficou no histórico. Carregar o projetor de visão resolveu.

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
          "attachment": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 262144, "output": 16384 }
        }
      }
    }
  }
}
```

## Falta testar

- Qualidade das respostas: atenção esparsa ligada e desligada, e UD-IQ4_XS contra Q4_K_M
- Mais respostas com o UD-IQ4_XS e batch 1024 em contexto longo
- Vulkan com MTP em contexto longo, em builds mais novos do llama.cpp
- Outras placas Arc

Se você tem uma Arc, abra uma issue com seus números, placa, driver e build do llama.cpp.

## Referências

- [Documentação SYCL do llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md)
- [kairo-local/b70-qwen4](https://github.com/kairo-local/b70-qwen4): onde encontrei a `GGML_SYCL_SPARSE_FA`, testada lá em uma Arc B70

## Licença

[MIT](LICENSE) para os scripts e textos deste repositório. O llama.cpp e o modelo têm licenças próprias.
