$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Host.UI.RawUI.WindowTitle = "Premiere Auto-Cut Builder v6.8 - Installing Dependencies"

$InstallDir = [System.IO.Path]::GetFullPath($PSScriptRoot.TrimEnd('\', '/'))
$BinDir     = Join-Path $InstallDir "bin"
$PyRootDir  = Join-Path $InstallDir "python"
$VenvDir    = Join-Path $InstallDir "venv"
$TempDir    = Join-Path $env:TEMP "PremiereAutoCut_v68_Setup"
$LogFile    = Join-Path $InstallDir "install_log.txt"
$FlagFile   = Join-Path $InstallDir "install_ok.flag"
$LockFile   = Join-Path $InstallDir "torch_constraints.txt"

New-Item -ItemType Directory -Force -Path $InstallDir, $BinDir, $PyRootDir, $TempDir -ErrorAction Stop | Out-Null
$env:PATH = "$BinDir;$env:PATH"

try { Start-Transcript -Path $LogFile -Append | Out-Null } catch {}

function Write-Step([string]$Msg) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor DarkCyan
    Write-Host "  $Msg" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor DarkCyan
}

function Download-File([string]$Url, [string]$OutFile, [string]$Label) {
    Write-Host "Downloading $Label..." -ForegroundColor White
    $curl = Join-Path $env:SystemRoot "System32\curl.exe"
    if (Test-Path $curl) {
        & $curl -fL --retry 3 --retry-delay 2 --progress-bar -o $OutFile $Url
        if ($LASTEXITCODE -eq 0 -and (Test-Path $OutFile) -and ((Get-Item $OutFile).Length -gt 0)) {
            return
        }
        Write-Host "[INFO] curl download failed (code $LASTEXITCODE); retrying with Invoke-WebRequest..." -ForegroundColor Yellow
        if (Test-Path $OutFile) { Remove-Item $OutFile -Force -ErrorAction SilentlyContinue }
    }
    Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing -ErrorAction Stop
    if (-not (Test-Path $OutFile) -or ((Get-Item $OutFile).Length -le 0)) {
        throw "Download produced an empty file for $Label"
    }
}

function Find-NvidiaSmi {
    $candidates = @(
        "C:\Windows\System32\nvidia-smi.exe",
        "C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    $cmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Test-UrlOk([string]$Url) {
    try {
        $req = [System.Net.WebRequest]::Create($Url)
        $req.Method = "HEAD"
        $req.Timeout = 8000
        $resp = $req.GetResponse()
        $resp.Close()
        return $true
    } catch {
        return $false
    }
}

try {
    Write-Host "Install folder: $InstallDir" -ForegroundColor Gray
    Write-Host "Log file      : $LogFile" -ForegroundColor Gray

    # STEP 1: Verify RTX GPU and pick PyTorch CUDA wheel index
    Write-Step "[1/7] Checking NVIDIA RTX GPU..."
    $gpuNames = @()
    $smi = Find-NvidiaSmi
    if ($smi) {
        try {
            $gpuNames += (& $smi --query-gpu=name --format=csv,noheader 2>$null | Where-Object { $_ -and $_.Trim() })
        } catch {}
    }
    if ($gpuNames.Count -eq 0) {
        try {
            $gpuNames += (Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name | Where-Object { $_ -and $_.Trim() })
        } catch {}
    }
    $gpuNames = @($gpuNames | ForEach-Object { $_.Trim() } | Select-Object -Unique)
    $rtxGpus = @($gpuNames | Where-Object { $_ -match '\bRTX\b' })

    if ($rtxGpus.Count -eq 0) {
        Write-Host "[ERROR] No NVIDIA RTX GPU detected." -ForegroundColor Red
        Write-Host "Detected GPUs: $($gpuNames -join ', ')" -ForegroundColor Yellow
        throw "Premiere Auto-Cut Builder requires an NVIDIA RTX GPU with drivers installed."
    }

    $primaryGpu = $rtxGpus[0]
    Write-Host "Detected RTX GPU: $primaryGpu" -ForegroundColor Green
    if (-not $smi) {
        Write-Host "[WARNING] nvidia-smi.exe not found. Install/update the latest NVIDIA Studio or Game Ready driver." -ForegroundColor Yellow
    }

    $isBlackwell = $primaryGpu -match 'RTX\s*50\d\d|RTX\s*50\b|RTX\s*PRO\s*6000|Blackwell'
    $candidateIndices = if ($isBlackwell) {
        @("https://download.pytorch.org/whl/cu128", "https://download.pytorch.org/whl/cu126", "https://download.pytorch.org/whl/cu124")
    } else {
        @("https://download.pytorch.org/whl/cu124", "https://download.pytorch.org/whl/cu126", "https://download.pytorch.org/whl/cu128")
    }
    $TorchIndex = $candidateIndices[0]
    foreach ($idxUrl in $candidateIndices) {
        if (Test-UrlOk "$idxUrl/torch/") {
            $TorchIndex = $idxUrl
            break
        }
    }
    Write-Host "PyTorch CUDA index: $TorchIndex" -ForegroundColor Gray

    # STEP 2: Portable uv.exe (fast Python + PyTorch installer)
    Write-Step "[2/7] Preparing portable Python manager (uv)..."
    $UvExe = Join-Path $BinDir "uv.exe"
    if (-not (Test-Path $UvExe)) {
        $uvZip = Join-Path $TempDir "uv.zip"
        $uvExt = Join-Path $TempDir "uv_extract"
        if (Test-Path $uvExt) { Remove-Item $uvExt -Recurse -Force -ErrorAction SilentlyContinue }
        Download-File "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" $uvZip "uv (Python manager)"
        Expand-Archive -Path $uvZip -DestinationPath $uvExt -Force -ErrorAction Stop
        $foundUv = Get-ChildItem -Path $uvExt -Filter "uv.exe" -Recurse | Select-Object -First 1
        if (-not $foundUv) { throw "uv.exe missing after extracting archive." }
        Copy-Item $foundUv.FullName -Destination $UvExe -Force -ErrorAction Stop
        Remove-Item $uvZip, $uvExt -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Host "uv ready: $UvExe" -ForegroundColor Green

    # STEP 3: Standalone Python 3.11 (must include tkinter)
    Write-Step "[3/7] Installing standalone Python 3.11..."
    $env:UV_PYTHON_INSTALL_DIR = $PyRootDir
    $ManagedPy = $null

    & $UvExe python install 3.11
    if ($LASTEXITCODE -eq 0) {
        $pyOut = (& $UvExe python find --managed-python 3.11 2>$null | Select-Object -First 1)
        if ($pyOut -and (Test-Path $pyOut.Trim())) {
            $ManagedPy = $pyOut.Trim()
        }
    } else {
        Write-Host "[WARNING] uv managed Python download failed; trying python.org fallback..." -ForegroundColor Yellow
    }

    $hasTk = $false
    if ($ManagedPy) {
        & $ManagedPy -c "import tkinter, venv" 2>$null
        if ($LASTEXITCODE -eq 0) { $hasTk = $true }
    }

    if (-not $hasTk) {
        $pyInst = Join-Path $TempDir "python-3.11.9-amd64.exe"
        $pyTarget = Join-Path $PyRootDir "cpython-3.11.9"
        Download-File "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe" $pyInst "Python 3.11.9"
        Write-Host "Installing Python 3.11.9 into $pyTarget..."
        $p = Start-Process -FilePath $pyInst -ArgumentList "/quiet InstallAllUsers=0 TargetDir=`"$pyTarget`" Include_tcltk=1 Include_pip=1 Include_launcher=0 PrependPath=0 Include_doc=0 Include_test=0" -Wait -PassThru
        Remove-Item $pyInst -Force -ErrorAction SilentlyContinue
        $candPy = Join-Path $pyTarget "python.exe"
        if (-not (Test-Path $candPy)) { throw "Python 3.11.9 install failed (exit code $($p.ExitCode))." }
        $ManagedPy = $candPy
    }
    Write-Host "Python ready: $ManagedPy" -ForegroundColor Green

    # STEP 4: Create isolated venv and install PyTorch CUDA (~2.5 GB)
    Write-Step "[4/7] Creating virtual environment & installing PyTorch CUDA (~2.5 GB)..."
    $VenvPy = Join-Path $VenvDir "Scripts\python.exe"
    if (-not (Test-Path $VenvPy)) {
        & $UvExe venv $VenvDir --python $ManagedPy --seed
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) {
            & $ManagedPy -m venv $VenvDir
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) {
                throw "Failed to create virtual environment at $VenvDir."
            }
        }
    }

    & $VenvPy -c "import torch; assert torch.cuda.is_available(); print('Existing CUDA PyTorch:', torch.__version__, torch.cuda.get_device_name(0))" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Downloading PyTorch & TorchVision from $TorchIndex..."
        & $UvExe pip install --python $VenvPy torch torchvision --index-url $TorchIndex
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[INFO] Retrying PyTorch install via pip..." -ForegroundColor Yellow
            & $VenvPy -m pip install --no-cache-dir torch torchvision --index-url $TorchIndex
            if ($LASTEXITCODE -ne 0) { throw "PyTorch CUDA installation failed." }
        }
    } else {
        Write-Host "CUDA PyTorch already installed - skipping re-download." -ForegroundColor Green
    }

    # Lock exact installed torch/torchvision versions so step 5 cannot replace CUDA wheels with CPU wheels
    $pinLines = & $VenvPy -c "import torch, torchvision; print('torch==' + torch.__version__); print('torchvision==' + torchvision.__version__)"
    if ($LASTEXITCODE -ne 0) { throw "Failed to verify installed PyTorch version." }
    $pinLines | Set-Content -Path $LockFile -Encoding ASCII
    Write-Host "Locked PyTorch wheels:" -ForegroundColor Gray
    $pinLines | ForEach-Object { Write-Host "  $_" -ForegroundColor Gray }

    # STEP 5: Install app dependencies (including transformers + SigLIP2 tokenizers)
    Write-Step "[5/7] Installing Premiere Auto-Cut Python packages..."
    & $VenvPy -m pip install --upgrade pip
    $packages = @(
        "gradio",
        "numpy",
        "opencv-python",
        "python-docx",
        "rapidfuzz>=3.9.0",
        "faster-whisper>=1.1.0",
        "open_clip_torch>=2.31.0,<4",
        "timm>=1.0.15",
        "transformers>=4.44.0",
        "sentencepiece",
        "protobuf",
        "transnetv2-pytorch",
        "yt-dlp[default,deno]",
        "google-auth",
        "google-auth-oauthlib",
        "google-api-python-client"
    )
    & $VenvPy -m pip install --upgrade-strategy only-if-needed -c $LockFile @packages
    if ($LASTEXITCODE -ne 0) { throw "One or more Python packages failed to install." }

    # STEP 6: Check system FFmpeg & FFprobe first; only install into bin/ if missing
    Write-Step "[6/7] Checking FFmpeg & FFprobe..."
    $FfmpegExe  = Join-Path $BinDir "ffmpeg.exe"
    $FfprobeExe = Join-Path $BinDir "ffprobe.exe"
    $FfmpegCmd  = $null
    $FfprobeCmd = $null

    $sysFf = Get-Command ffmpeg -ErrorAction SilentlyContinue
    $sysFp = Get-Command ffprobe -ErrorAction SilentlyContinue
    if ($sysFf -and $sysFp) {
        $FfmpegCmd  = $sysFf.Source
        $FfprobeCmd = $sysFp.Source
        Write-Host "FFmpeg already installed on system - skipping download: $FfmpegCmd" -ForegroundColor Green
    } elseif ((Test-Path $FfmpegExe) -and (Test-Path $FfprobeExe)) {
        $FfmpegCmd  = $FfmpegExe
        $FfprobeCmd = $FfprobeExe
        Write-Host "Portable FFmpeg already present in bin/ - skipping download." -ForegroundColor Green
    } else {
        $ffOk = $false
        try {
            $ffZip = Join-Path $TempDir "ffmpeg.zip"
            $ffExt = Join-Path $TempDir "ffmpeg_extract"
            if (Test-Path $ffExt) { Remove-Item $ffExt -Recurse -Force -ErrorAction SilentlyContinue }
            Download-File "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" $ffZip "FFmpeg essentials (gyan.dev)"
            Write-Host "Extracting FFmpeg..."
            Expand-Archive -Path $ffZip -DestinationPath $ffExt -Force -ErrorAction Stop
            $srcFfmpeg  = Get-ChildItem -Path $ffExt -Filter "ffmpeg.exe" -Recurse | Select-Object -First 1
            $srcFfprobe = Get-ChildItem -Path $ffExt -Filter "ffprobe.exe" -Recurse | Select-Object -First 1
            if ($srcFfmpeg -and $srcFfprobe) {
                Copy-Item $srcFfmpeg.FullName -Destination $FfmpegExe -Force -ErrorAction Stop
                Copy-Item $srcFfprobe.FullName -Destination $FfprobeExe -Force -ErrorAction Stop
                $FfmpegCmd  = $FfmpegExe
                $FfprobeCmd = $FfprobeExe
                $ffOk = $true
            }
            Remove-Item $ffZip, $ffExt -Recurse -Force -ErrorAction SilentlyContinue
        } catch {
            Write-Host "[WARNING] Direct FFmpeg download failed ($($_.Exception.Message))." -ForegroundColor Yellow
        }

        if (-not $ffOk -and (Get-Command winget -ErrorAction SilentlyContinue)) {
            Write-Host "Trying winget install for Gyan.FFmpeg..."
            & winget install -e --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements
            $foundPkg = Get-ChildItem -Path "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter "ffmpeg.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($foundPkg) {
                $pkgDir = $foundPkg.DirectoryName
                if (Test-Path (Join-Path $pkgDir "ffprobe.exe")) {
                    Copy-Item (Join-Path $pkgDir "ffmpeg.exe") -Destination $FfmpegExe -Force
                    Copy-Item (Join-Path $pkgDir "ffprobe.exe") -Destination $FfprobeExe -Force
                    $FfmpegCmd  = $FfmpegExe
                    $FfprobeCmd = $FfprobeExe
                    $ffOk = $true
                }
            }
        }
        if (-not $ffOk) { throw "Could not install FFmpeg & FFprobe. Check internet and re-run repair_setup.bat." }
        Write-Host "FFmpeg installed to bin/: $FfmpegCmd" -ForegroundColor Green
    }

    # STEP 7: Auto-install Ollama & pull qwen2.5:7b
    Write-Step "[7/7] Installing Ollama & pulling qwen2.5:7b (~4.7 GB)..."
    function Find-OllamaExe {
        $cmd = Get-Command ollama -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        $c1 = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
        if (Test-Path $c1) { return $c1 }
        $c2 = "C:\Program Files\Ollama\ollama.exe"
        if (Test-Path $c2) { return $c2 }
        return $null
    }

    $OllamaExe = Find-OllamaExe
    if (-not $OllamaExe) {
        try {
            $olInst = Join-Path $TempDir "OllamaSetup.exe"
            Download-File "https://ollama.com/download/OllamaSetup.exe" $olInst "Ollama installer"
            Write-Host "Installing Ollama silently..."
            Start-Process -FilePath $olInst -ArgumentList "/VERYSILENT /NORESTART /SP-" -Wait
            Remove-Item $olInst -Force -ErrorAction SilentlyContinue
        } catch {
            Write-Host "[WARNING] Direct Ollama download failed ($($_.Exception.Message)). Trying winget..." -ForegroundColor Yellow
            if (Get-Command winget -ErrorAction SilentlyContinue) {
                & winget install -e --id Ollama.Ollama --accept-source-agreements --accept-package-agreements
            }
        }
        $OllamaExe = Find-OllamaExe
    }

    if ($OllamaExe) {
        Write-Host "Ollama ready: $OllamaExe" -ForegroundColor Green
        $olAlive = $false
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 -UseBasicParsing
            if ($r.StatusCode -eq 200) { $olAlive = $true }
        } catch {}
        if (-not $olAlive) {
            Write-Host "Starting Ollama server..."
            Start-Process -FilePath $OllamaExe -ArgumentList "serve" -WindowStyle Hidden
            for ($i = 0; $i -lt 30; $i++) {
                Start-Sleep -Seconds 1
                try {
                    $r = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 -UseBasicParsing
                    if ($r.StatusCode -eq 200) { $olAlive = $true; break }
                } catch {}
            }
        }
        if ($olAlive) {
            $modelList = (& $OllamaExe list 2>$null) -join "`n"
            if ($modelList -notmatch 'qwen2\.5:7b') {
                Write-Host "Pulling qwen2.5:7b (~4.7 GB - used for AI query rewriting & show hints)..."
                & $OllamaExe pull qwen2.5:7b
                if ($LASTEXITCODE -ne 0) {
                    Write-Host "[WARNING] qwen2.5:7b pull did not finish. Re-run repair_setup.bat later to retry." -ForegroundColor Yellow
                }
            } else {
                Write-Host "qwen2.5:7b is already installed - skipping pull." -ForegroundColor Green
            }
        } else {
            Write-Host "[WARNING] Ollama did not respond yet on 127.0.0.1:11434. Re-run repair_setup.bat later to pull qwen2.5:7b." -ForegroundColor Yellow
        }
    } else {
        Write-Host "[WARNING] Ollama could not be installed automatically. App still works without it." -ForegroundColor Yellow
    }

    # Final Smoke Verification
    Write-Step "Verifying installation..."
    $verifyCode = @"
import importlib, torch
mods = [
    'gradio', 'numpy', 'cv2', 'docx', 'rapidfuzz', 'faster_whisper',
    'open_clip', 'timm', 'transformers', 'sentencepiece', 'google.protobuf',
    'transnetv2_pytorch', 'yt_dlp', 'googleapiclient', 'tkinter'
]
for m in mods:
    importlib.import_module(m)
print('Imports OK:', len(mods))
print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
else:
    print('[WARNING] CUDA not active yet. Install/update the latest NVIDIA driver and restart Windows.')
"@
    & $VenvPy -c $verifyCode
    if ($LASTEXITCODE -ne 0) { throw "Import verification failed." }

    & $FfmpegCmd -version 2>$null | Select-Object -First 1 | Out-Null
    & $FfprobeCmd -version 2>$null | Select-Object -First 1 | Out-Null

    $flagContent = @(
        "Version=6.8.0",
        "Installed=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
        "GPU=$primaryGpu",
        "TorchIndex=$TorchIndex"
    )
    $flagContent | Set-Content -Path $FlagFile -Encoding ASCII

    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "  ALL DONE! Premiere Auto-Cut Builder v6.8 is ready." -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "  1. Google Drive links: place credentials.json in $InstallDir" -ForegroundColor Gray
    Write-Host "  2. YouTube downloads : sign into YouTube in Firefox (default)" -ForegroundColor Gray
    Start-Sleep -Seconds 3
    exit 0
} catch {
    Write-Host ""
    Write-Host "[SETUP FAILED] $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Full log saved to: $LogFile" -ForegroundColor Yellow
    Write-Host "You can re-run repair_setup.bat inside: $InstallDir" -ForegroundColor Yellow
    Write-Host ""
    Read-Host "Press Enter to close"
    exit 1
} finally {
    try { Stop-Transcript | Out-Null } catch {}
}
