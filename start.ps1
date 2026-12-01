param(
    [string]$Backend = "auto",
    [string]$ModelName = "Panini-1-Q4_K_M.gguf",
    [string]$ModelApiUrl = "http://127.0.0.1:8080/v1/chat/completions",
    [int]$ApiPort = 8000,
    [int]$UiPort = 8501
)

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$LlamaServer = Join-Path $Root "bin\llama\llama-server.exe"
$GgufFile = Get-ChildItem -Path (Join-Path $Root "models") -Filter "*.gguf" -ErrorAction SilentlyContinue | Select-Object -First 1

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Create .venv and install backend/requirements.txt first."
    exit 1
}

$StartedLlama = $null
if ((Test-Path $LlamaServer) -and $GgufFile) {
    $listening = $false
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:8080/health" -TimeoutSec 1 -ErrorAction Stop
        $listening = $true
    } catch { }

    if (-not $listening) {
        Write-Host "Starting Panini-1 inference server with $($GgufFile.Name)..."
        $StartedLlama = Start-Process -FilePath $LlamaServer -ArgumentList @(
            "-m", $GgufFile.FullName,
            "--jinja",
            "-ngl", "0",
            "-c", "8192",
            "--host", "127.0.0.1",
            "--port", "8080"
        ) -PassThru -WindowStyle Hidden

        $ready = $false
        for ($i = 0; $i -lt 30; $i++) {
            Start-Sleep -Seconds 1
            try {
                $null = Invoke-RestMethod -Uri "http://127.0.0.1:8080/health" -TimeoutSec 1 -ErrorAction Stop
                $ready = $true
                break
            } catch { }
        }
        if (-not $ready) {
            if ($StartedLlama -and -not $StartedLlama.HasExited) { Stop-Process -Id $StartedLlama.Id -Force }
            Write-Error "Panini-1 inference server failed to become healthy on port 8080 within 30s."
            exit 1
        }
        Write-Host "Panini-1 inference server ready on http://127.0.0.1:8080"
    }
}

$env:MODEL_BACKEND = $Backend
$env:MODEL_NAME = $ModelName
$env:MODEL_API_URL = $ModelApiUrl
$env:PANINI_API_URL = "http://127.0.0.1:$ApiPort"

$ApiProc = Start-Process -FilePath $VenvPython -ArgumentList @(
    "-m", "uvicorn", "app.main:app",
    "--app-dir", (Join-Path $Root "backend"),
    "--host", "127.0.0.1",
    "--port", "$ApiPort"
) -PassThru -WindowStyle Hidden

try {
    Write-Host "Panini API running on http://127.0.0.1:$ApiPort"
    Write-Host "Launching Panini Streamlit UI on http://127.0.0.1:$UiPort"
    & $VenvPython -m streamlit run (Join-Path $Root "ui\app.py") --server.address 127.0.0.1 --server.port $UiPort
} finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($StartedLlama -and -not $StartedLlama.HasExited) {
        Stop-Process -Id $StartedLlama.Id -Force -ErrorAction SilentlyContinue
    }
}
