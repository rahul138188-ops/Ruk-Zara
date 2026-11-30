$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
function Run([string]$Exe, [string[]]$ArgList) {
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $ArgList" }
}
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (!(Test-Path $python)) {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            Run 'py' @('-3.11','-m','venv','.venv')
        } elseif (Get-Command python -ErrorAction SilentlyContinue) {
            Run 'python' @('-c','import sys; assert sys.version_info[:2] == (3,11) and sys.maxsize > 2**32')
            Run 'python' @('-m','venv','.venv')
        } else { throw 'Install 64-bit Python 3.11 for Windows, then run setup.bat again.' }
    }
    Run $python @('-c','import sys; assert sys.version_info[:2] == (3,11) and sys.maxsize > 2**32')
    Run $python @('-m','scripts.check_hardware')
    Run $python @('-m','pip','install','--upgrade','pip')
    Run $python @('-m','pip','install','--index-url','https://download.pytorch.org/whl/cpu','torch==2.6.0')
    Run $python @('-m','pip','install','-r','requirements.txt')
    $cpuWheel = 'https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.36/llama_cpp_python-0.3.36-py3-none-win_amd64.whl#sha256=ae5e88a2cf464e5a2dde7c8898c2d5c71cc24d03cac6396bf7509456bde0b9fb'
    $gpuWheel = 'https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.36-cu124/llama_cpp_python-0.3.36-py3-none-win_amd64.whl#sha256=7086b98420cf9cca5e3f14181edc4332038bfb0a0e380370a693806bb527911f'
    $freshConfig = !(Test-Path '.env')
    if ($freshConfig) { Copy-Item '.env.example' '.env' }
    $gpuReady = $false
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $gpuInfo = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1
        $vram = 0
        $gpuReady = [int]::TryParse([string]$gpuInfo, [ref]$vram) -and $vram -ge 3000
    }
    if ($freshConfig -and $gpuReady) {
        (Get-Content .env) -replace '^RZ_GPU_LAYERS=0$', 'RZ_GPU_LAYERS=16' | Set-Content .env -Encoding ascii
    }
    $layers = & $python -c 'from app.config import LAYERS; print(LAYERS)'
    $tryCuda = $gpuReady -and $layers -ne '0'
    if ($tryCuda) {
        try {
            Run $python @('-m','pip','install','--force-reinstall','--no-deps',$gpuWheel)
            Run $python @('-m','pip','install','diskcache','jinja2','typing-extensions')
            Run $python @('-c','from llama_cpp import llama_supports_gpu_offload; assert llama_supports_gpu_offload()')
        } catch {
            Write-Host 'CUDA runtime unavailable. Installing CPU inference.'
            $tryCuda = $false
        }
    }
    if (!$tryCuda) { Run $python @('-m','pip','install','--force-reinstall','--no-deps',$cpuWheel) }
    # Resolve the binding's remaining dependencies after selecting a wheel.
    Run $python @('-m','pip','install','llama-cpp-python==0.3.36')
    Run $python @('-m','pip','check')
    Run $python @('-m','scripts.download_models')
    try { Run $python @('-m','scripts.smoke') } catch {
        if (!$tryCuda) { throw }
        Write-Host 'Accelerated smoke test failed. Retrying with the CPU wheel.'
        Run $python @('-m','pip','install','--force-reinstall','--no-deps',$cpuWheel)
        Run $python @('-m','scripts.smoke')
    }
    Write-Host 'Ruk Zara is ready. Start it with run.bat.' -ForegroundColor Green
} catch {
    Write-Host $_ -ForegroundColor Red
    Write-Host 'See README.md for installation and troubleshooting. Re-running setup reuses verified weights.'
    exit 1
}

