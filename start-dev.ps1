$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendDir = Join-Path $root "backend"
$frontendDir = Join-Path $root "frontend"

$backendPy = Join-Path $backendDir ".venv\Scripts\python.exe"
if (-not (Test-Path $backendPy)) {
  Write-Error "Missing backend virtual environment at $backendPy"
  exit 1
}

$env:PATH = "C:\Program Files\nodejs;" + $env:PATH

Write-Host "Starting VeriFace FastAPI backend on http://127.0.0.1:8000 ..."
$apiProc = Start-Process -FilePath $backendPy -ArgumentList "-m uvicorn app:app --host 127.0.0.1 --port 8000" -WorkingDirectory $backendDir -PassThru

Write-Host "Starting VeriFace React + Vite frontend on http://127.0.0.1:5173 ..."
$webProc = Start-Process -FilePath "npm.cmd" -ArgumentList "run dev" -WorkingDirectory $frontendDir -PassThru

Write-Host "VeriFace AI Verification Studio running (API PID: $($apiProc.Id), Web PID: $($webProc.Id))."
Write-Host "Open http://127.0.0.1:5173 in your browser. Press Enter to stop both servers."
Read-Host | Out-Null

Stop-Process -Id $apiProc.Id, $webProc.Id -Force -ErrorAction SilentlyContinue
