<#
.SYNOPSIS
    Starts llama-server (SYCL) with Qwen4-35B-A3B on an Intel Arc A770 16GB, with sparse flash attention on.
    Inicia o llama-server (SYCL) com o Qwen4-35B-A3B na Intel Arc A770 16GB, com atencao esparsa ligada.

.EXAMPLE
    .\start-qwen4-35b.ps1 -LlamaDir C:\llama-sycl -Model C:\models\Qwen4-35B-A3B-Q4_K_M.gguf

.EXAMPLE
    .\start-qwen4-35b.ps1 -LlamaDir C:\llama-sycl -Model C:\models\Qwen4-35B-A3B-Q4_K_M.gguf -Context 262144

.EXAMPLE
    # Setup in use now / configuracao em uso: Unsloth UD-IQ4_XS, 256k, vision / visao, batch 1024
    .\start-qwen4-35b.ps1 -LlamaDir C:\llama-sycl -Model C:\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -Mmproj C:\models\mmproj-BF16.gguf -Context 262144 -NCpuMoe 24 -UBatch 1024

.EXAMPLE
    # Only print the command / so mostra o comando
    .\start-qwen4-35b.ps1 -LlamaDir C:\llama-sycl -Model C:\models\Qwen4-35B-A3B-Q4_K_M.gguf -DryRun
#>
[CmdletBinding()]
param(
    # Folder with the official llama.cpp win-sycl-x64 build / pasta do build oficial win-sycl-x64
    [Parameter(Mandatory)][string]$LlamaDir,
    [Parameter(Mandatory)][string]$Model,
    # Vision projector; leave empty for text only / projetor de visao; vazio = so texto
    [string]$Mmproj = "",
    [ValidateSet(32768, 131072, 262144)][int]$Context = 131072,
    # MoE layers kept on the CPU; -1 picks a value from the context size and free VRAM
    # Camadas MoE na CPU; -1 escolhe pelo contexto e pela VRAM livre
    [int]$NCpuMoe = -1,
    [int]$Threads = 12,
    [int]$ThreadsBatch = 16,
    # Physical batch; 1024 reads prompts faster but needs about 650 MB more VRAM
    # Batch fisico; 1024 le o prompt mais rapido, mas pede uns 650 MB a mais de VRAM
    [ValidateSet(512, 1024, 2048)][int]$UBatch = 512,
    [int]$Port = 8080,
    # Turns sparse attention off, for A/B tests / desliga a atencao esparsa, para comparar
    [switch]$NoSparse,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$server = Join-Path $LlamaDir "llama-server.exe"
$syclLs = Join-Path $LlamaDir "sycl-ls.exe"
foreach ($f in @($server, $syclLs, $Model)) {
    if (-not (Test-Path -LiteralPath $f)) { throw "Not found / nao encontrado: $f" }
}
if ($Mmproj -and -not (Test-Path -LiteralPath $Mmproj)) { throw "Not found / nao encontrado: $Mmproj" }

# 1. Use only the A770 (hides the Intel iGPU) / usa so a A770 (esconde a iGPU)
Remove-Item Env:\ONEAPI_DEVICE_SELECTOR -ErrorAction SilentlyContinue
$env:ZES_ENABLE_SYSMAN = "1"
$devices = & $syclLs | Out-String
if ($devices -notmatch "\[level_zero:gpu\]\[level_zero:(\d+)\].*Arc\(TM\)\s*A770") {
    throw "Arc A770 not found by sycl-ls / A770 nao encontrada pelo sycl-ls:`n$devices"
}
$env:ONEAPI_DEVICE_SELECTOR = "level_zero:$($Matches[1])"

# 2. SYCL settings / ajustes do SYCL
$env:SYCL_CACHE_PERSISTENT       = "1"   # keeps compiled kernels between runs / guarda os kernels compilados
$env:GGML_SYCL_ENABLE_GRAPH      = "1"
$env:GGML_SYCL_ENABLE_FLASH_ATTN = "1"
$env:GGML_SYCL_FA_ONEDNN         = "1"
$env:GGML_SYCL_ENABLE_DNN        = "1"
$env:GGML_SYCL_SPARSE_FA         = if ($NoSparse) { "0" } else { "1" }

# 3. How many MoE layers stay on the CPU / quantas camadas MoE ficam na CPU
if ($NCpuMoe -lt 0) {
    $NCpuMoe = @{ 32768 = 18; 131072 = 22; 262144 = 26 }[$Context]
    if ($Mmproj) { $NCpuMoe += 2 }
    # Room for the larger batch / espaco para o batch maior
    $NCpuMoe += @{ 512 = 0; 1024 = 1; 2048 = 3 }[$UBatch]
    $ErrorActionPreference = "Continue"
    $list = & $server --list-devices 2>&1 | Out-String
    $ErrorActionPreference = "Stop"
    if ($list -match "A770[^\r\n]*?(\d+)\s*MiB free") {
        $free = [int]$Matches[1]
        # ~480 MiB per layer; below 14300 MiB free, move more layers to the CPU
        # ~480 MiB por camada; com menos de 14300 MiB livres, manda mais camadas para a CPU
        if ($free -lt 14300) {
            $NCpuMoe = [math]::Min(38, $NCpuMoe + [int][math]::Ceiling((14400 - $free) / 480.0))
        }
        # Nothing else on the card (monitors on the iGPU): move layers back to the GPU; vision keeps more slack
        # Placa sem outros programas (monitores na iGPU): traz camadas de volta para a GPU; com visao, folga maior
        elseif ($free -ge 15200) {
            $base = if ($Mmproj) { 14700 } else { 14200 }
            $NCpuMoe -= [int][math]::Floor(($free - $base) / 500.0)
        }
        Write-Host "Free VRAM / VRAM livre: $free MiB"
    }
}

$serverArgs = @(
    "-m", $Model,
    "--load-mode", "none",
    "--alias", "qwen4-35b-a3b",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-sm", "none", "-mg", "0",
    "-np", "1",
    "-c", "$Context",
    "-fa", "on",
    "-ctk", "q8_0", "-ctv", "q8_0",
    "-t", "$Threads", "-tb", "$ThreadsBatch",
    "-b", "2048", "-ub", "$UBatch",
    "--jinja",
    "--reasoning-format", "deepseek",
    "--temp", "0.6", "--top-p", "0.95", "--top-k", "20",
    "--fit", "off",
    "-ngl", "999",
    "--n-cpu-moe", "$NCpuMoe"
)
if ($Mmproj) { $serverArgs += @("--mmproj", $Mmproj) }

Write-Host "GGML_SYCL_SPARSE_FA=$($env:GGML_SYCL_SPARSE_FA) | context $Context | --n-cpu-moe $NCpuMoe | http://127.0.0.1:$Port/v1"
if ($DryRun) {
    Write-Host "$server $($serverArgs -join ' ')"
    return
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is in use; stop that server first / a porta $Port esta em uso; pare o outro servidor antes"
}
& $server @serverArgs
