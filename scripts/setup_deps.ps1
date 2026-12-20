[CmdletBinding()]
param(
    [ValidateSet('auto', 'cuda', 'directml', 'cpu')]
    [string]$Mode = 'auto',
    [string]$CudaIndex = '',
    [string]$PythonExe = ''
)

$ErrorActionPreference = 'Stop'

function Resolve-BasePython {
    param([string]$Requested)

    $candidates = @()
    if ($Requested -and $Requested.Trim().Length -gt 0) {
        $candidates += ,@($Requested.Trim())
    } else {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            $candidates += ,@('py', '-3.12')
            $candidates += ,@('py', '-3')
        }
        if (Get-Command python -ErrorAction SilentlyContinue) {
            $candidates += ,@('python')
        }
    }

    foreach ($cand in $candidates) {
        $exe = $cand[0]
        $prefix = @()
        if ($cand.Count -gt 1) {
            $prefix = $cand[1..($cand.Count - 1)]
        }
        try {
            $resolved = & $exe @prefix -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $resolved) {
                $path = ($resolved | Select-Object -Last 1).ToString().Trim()
                if ($path -and (Test-Path -LiteralPath $path)) {
                    return $path
                }
            }
        } catch {
            continue
        }
    }

    throw "Uygun Python kurulumu bulunamadi. Python 3.12 (PATH ve Tcl/Tk secili) kurup tekrar deneyin veya -PythonExe parametresi verin."
}

function Get-NvidiaCudaIndex {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) {
        return $null
    }
    try {
        $output = (& $smi.Source 2>$null) -join "`n"
        if ($LASTEXITCODE -eq 0 -and $output -match 'CUDA Version:\s+(\d+\.\d+)') {
            $supported = [version]$Matches[1]
            if ($supported -ge [version]'12.8') { return 'https://download.pytorch.org/whl/cu128' }
            if ($supported -ge [version]'12.4') { return 'https://download.pytorch.org/whl/cu124' }
        }
    } catch {
        Write-Verbose "NVIDIA surucusu sorgulanamadi: $_"
    }
    return $null
}

function Install-Torch {
    param([string]$Index)
    $build = $Index.TrimEnd('/').Split('/')[-1]
    $existing = & $venvPython -c "import importlib.metadata as m; print(m.version('torch') if 'torch' in {d.metadata['Name'].lower() for d in m.distributions()} else '')"
    $installArgs = @('install', 'torch', 'torchvision', '--index-url', $Index)
    if ($existing -and $existing.Trim() -notlike "*+$build") {
        $installArgs += '--force-reinstall'
    }
    & $venvPython -m pip @installArgs | Out-Host
    return ($LASTEXITCODE -eq 0)
}

$root = Split-Path -Parent $PSScriptRoot
$venvDir = Join-Path $root '.venv'
$venvPython = Join-Path $venvDir 'Scripts\python.exe'
$reqFile = Join-Path $root 'requirements.txt'
$configPath = Join-Path $root 'data\config.json'

if (-not (Test-Path -LiteralPath $reqFile)) {
    throw "requirements.txt bulunamadi: $reqFile"
}

$basePython = Resolve-BasePython -Requested $PythonExe
Write-Host "Kullanilan Python: $basePython"

$verRaw = & $basePython -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
if ($LASTEXITCODE -ne 0) {
    throw "Python surumu okunamadi."
}
$verParts = $verRaw.Trim().Split('.')
$major = [int]$verParts[0]
$minor = [int]$verParts[1]
if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 10)) {
    throw "Python 3.10 veya ustu gerekli (bulunan: $verRaw). Onerilen surum: Python 3.12."
}
if ($major -eq 3 -and $minor -ge 13) {
    Write-Warning "Python $verRaw algilandi. PyTorch/EasyOCR uyumlulugu icin Python 3.12 onerilir."
}

& $basePython -c "import tkinter" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "tkinter modulu bulunamadi. Python kurulumunda 'tcl/tk and IDLE' secenegini etkinlestirin."
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Host "Sanal ortam olusturuluyor: $venvDir"
    & $basePython -m venv $venvDir
    if ($LASTEXITCODE -ne 0) {
        throw "Sanal ortam (.venv) olusturulamadi."
    }
} else {
    Write-Host "Mevcut sanal ortam kullanilacak: $venvDir"
}

Write-Host "pip guncelleniyor..."
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "pip guncellenemedi."
}

$selectedMode = $Mode
$cpuIndex = 'https://download.pytorch.org/whl/cpu'
$chosenCudaIndex = $CudaIndex
if (-not $chosenCudaIndex -and $Mode -in @('auto', 'cuda')) {
    $chosenCudaIndex = Get-NvidiaCudaIndex
}
if ($Mode -eq 'auto') {
    $selectedMode = if ($chosenCudaIndex) { 'cuda' } else { 'directml' }
}
if ($selectedMode -eq 'cuda' -and -not $chosenCudaIndex) {
    throw "CUDA paketi secilemedi. Desteklenen surucu kurun veya -CudaIndex belirtin."
}
$torchIndex = if ($selectedMode -eq 'cuda') { $chosenCudaIndex } else { $cpuIndex }
Write-Host "PyTorch kuruluyor: $torchIndex"
$torchOk = Install-Torch -Index $torchIndex
if ($torchOk -and $selectedMode -eq 'cuda') {
    & $venvPython -c "import torch; print(torch.ones(1, device='cuda').cpu().item())"
    $torchOk = ($LASTEXITCODE -eq 0)
}
if (-not $torchOk -and $Mode -eq 'auto' -and $selectedMode -eq 'cuda') {
    Write-Warning "CUDA kurulum veya calisma testi basarisiz. CPU PyTorch ve DirectML denenecek."
    $selectedMode = 'directml'
    $torchOk = Install-Torch -Index $cpuIndex
}
if (-not $torchOk) {
    throw "PyTorch/torchvision kurulumu veya calisma testi basarisiz."
}

Write-Host "Uygulama bagimliliklari kuruluyor (requirements.txt)..."
& $venvPython -m pip install -r $reqFile
if ($LASTEXITCODE -ne 0) {
    throw "requirements.txt paketleri kurulamadi."
}

# Auto installs DirectML as a second candidate even when CUDA works.
if ($selectedMode -eq 'directml' -or $Mode -eq 'auto') {
    Write-Host "DirectML ve ONNX paketleri kuruluyor..."
    & $venvPython -m pip install 'onnx>=1.16,<2' 'onnxruntime-directml>=1.20,<2'
    if ($LASTEXITCODE -ne 0) {
        if ($Mode -eq 'directml') { throw "DirectML kurulumu basarisiz." }
        Write-Warning "DirectML kurulumu basarisiz. Mevcut CUDA/CPU calisma ortami kullanilacak."
    }
}

$env:PYTHONPATH = Join-Path $root 'src'
$env:PYTHONUTF8 = '1'
$env:EASYOCR_MODULE_PATH = Join-Path $root 'data\.cache\easyocr'
$env:YOLO_CONFIG_DIR = Join-Path $root 'data\.cache\ultralytics'

if (-not (Test-Path -LiteralPath $configPath)) {
    Write-Host "Varsayilan yapilandirma olusturuluyor: data\config.json"
    $env:FARMBOT_SETUP_ROOT = $root
    $initCode = @'
import os
from pathlib import Path
from farmbot.config import AppConfig
from farmbot.storage import FarmbotStorage

root = Path(os.environ['FARMBOT_SETUP_ROOT'])
cfg = AppConfig.default()
cfg.capture_mode = 'mss'
model_rel = 'models/metin_yolo_best.pt'
if (root / model_rel).is_file():
    cfg.yolo_model_path = model_rel
with FarmbotStorage(root / 'data') as store:
    store.save_config(cfg)
print('Config saved:', store.config_path, 'model:', cfg.yolo_model_path)
'@
    try {
        & $venvPython -c $initCode
    } finally {
        Remove-Item Env:FARMBOT_SETUP_ROOT -ErrorAction SilentlyContinue
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Varsayilan data\config.json olusturulamadi."
    }
} else {
    Write-Host "Mevcut data\config.json korundu."
}

Write-Host "Kurulum ve model cikarimi dogrulaniyor..."
& $venvPython -m farmbot.main --hardware-check --data-dir (Join-Path $root 'data')
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Uyumluluk testi model cikarimini dogrulayamadi. Yukaridaki tanilari kontrol edin."
}

Write-Host ""
Write-Host "Kurulum tamamlandi! Uygulamayi baslatmak icin:"
Write-Host "  .\Farmbot.cmd"
Write-Host "veya:"
Write-Host "  .\scripts\run_farmbot.ps1"
exit 0
