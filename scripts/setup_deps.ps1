[CmdletBinding()]
param(
    [ValidateSet('auto', 'cuda', 'cpu')]
    [string]$Mode = 'auto',
    [string]$CudaIndex = 'https://download.pytorch.org/whl/cu128',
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

function Test-NvidiaGpu {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) {
        return $false
    }
    try {
        $output = & $smi.Source -L 2>$null
        return ($LASTEXITCODE -eq 0 -and ($output -join "`n").Trim().Length -gt 0)
    } catch {
        return $false
    }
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
if ($selectedMode -eq 'auto') {
    if (Test-NvidiaGpu) {
        $selectedMode = 'cuda'
        Write-Host "NVIDIA GPU algilandi -> CUDA kurulumu secildi."
    } else {
        $selectedMode = 'cpu'
        Write-Host "NVIDIA GPU algilanmadi -> CPU kurulumu secildi."
    }
}

if ($selectedMode -eq 'cuda') {
    $torchIndex = $CudaIndex
    Write-Host "PyTorch (CUDA) kuruluyor: $torchIndex"
} else {
    $torchIndex = 'https://download.pytorch.org/whl/cpu'
    Write-Host "PyTorch (CPU) kuruluyor: $torchIndex"
}

& $venvPython -m pip install torch torchvision --index-url $torchIndex
if ($LASTEXITCODE -ne 0) {
    throw "PyTorch/torchvision kurulumu basarisiz oldu. Gerekirse '-Mode cpu' veya farkli '-CudaIndex' deneyin."
}

Write-Host "Uygulama bagimliliklari kuruluyor (requirements.txt)..."
& $venvPython -m pip install -r $reqFile
if ($LASTEXITCODE -ne 0) {
    throw "requirements.txt paketleri kurulamadi."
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

Write-Host "Kurulum dogrulaniyor..."
$verifyCode = @"
import cv2
import easyocr
import mss
import numpy
import PIL
import psutil
import tkinter
import torch
import ultralytics
import farmbot

print('farmbot:', farmbot.__version__)
print('torch:', torch.__version__, '| cuda_available:', torch.cuda.is_available())
print('numpy:', numpy.__version__, '| cv2:', cv2.__version__, '| ultralytics:', ultralytics.__version__)
"@
& $venvPython -c $verifyCode
if ($LASTEXITCODE -ne 0) {
    throw "Paket dogrulamasi basarisiz oldu."
}

Write-Host ""
Write-Host "Kurulum tamamlandi! Uygulamayi baslatmak icin:"
Write-Host "  .\Farmbot.cmd"
Write-Host "veya:"
Write-Host "  .\scripts\run_farmbot.ps1"
exit 0
