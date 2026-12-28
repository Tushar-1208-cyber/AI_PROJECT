# AgriPest Safe Windows Startup Script
# Starts both the Flask backend (port 5000) and static frontend (port 8000).
# Press Ctrl+C in this window to stop both servers cleanly.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RepoRoot "AI_PROJECT\backend"
$FrontendDir = Join-Path $RepoRoot "AI_PROJECT\ai"

# Pick Python 3.11 if available, otherwise fall back to default python
$PythonCmd = "python"
$PythonArgsPrefix = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    $null = & py -3.11 --version 2>$null
    if ($LASTEXITCODE -eq 0) {
        $PythonCmd = "py"
        $PythonArgsPrefix = @("-3.11")
    }
}

Write-Host "==========================================" -ForegroundColor Green
Write-Host "  AgriPest - Starting Backend & Frontend  " -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Green

$BackendProc = $null
$FrontendProc = $null

try {
    Write-Host "[1/2] Starting Flask Backend on http://127.0.0.1:5000 ..."
    $BackendArgs = $PythonArgsPrefix + @("app.py")
    $BackendProc = Start-Process -FilePath $PythonCmd -ArgumentList $BackendArgs -WorkingDirectory $BackendDir -PassThru -NoNewWindow

    Write-Host "[2/2] Starting Frontend on http://localhost:8000 ..."
    $FrontendArgs = $PythonArgsPrefix + @("-m", "http.server", "8000")
    $FrontendProc = Start-Process -FilePath $PythonCmd -ArgumentList $FrontendArgs -WorkingDirectory $FrontendDir -PassThru -NoNewWindow

    Start-Sleep -Seconds 3
    Write-Host ""
    Write-Host "AgriPest is running!" -ForegroundColor Cyan
    Write-Host "  Frontend: http://localhost:8000" -ForegroundColor Cyan
    Write-Host "  Backend:  http://127.0.0.1:5000/health" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Press Ctrl+C to stop both servers." -ForegroundColor Yellow

    Start-Process "http://localhost:8000" | Out-Null

    while ($true) {
        Start-Sleep -Seconds 2
        if ($BackendProc.HasExited -and $FrontendProc.HasExited) {
            break
        }
    }
}
finally {
    Write-Host ""
    Write-Host "Stopping AgriPest servers..." -ForegroundColor Yellow
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($FrontendProc -and -not $FrontendProc.HasExited) {
        Stop-Process -Id $FrontendProc.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Stopped." -ForegroundColor Green
}
