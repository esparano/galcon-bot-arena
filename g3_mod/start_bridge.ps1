<#
.SYNOPSIS
    Starts the Galcon Playtest (g3) external bot bridge for MiniZero MCTS,
    AClaybrook Gen 6.5 (Pure + Search), and all galcon-bot-arena bots.

.DESCRIPTION
    By default launches:
      1. The full Linux/WSL2 bot worker on 127.0.0.1:17420 (with compiled C++
         sim_core.so, all 15 galcon-bot-arena bots, AClaybrook Gen 6.5, and
         MiniZero 50-sim Entity Transformer MCTS).
      2. The native Windows SQLite WAL relay polling g3_mod\nnarcade\local.sqlite
         (zero cross-OS SQLite WAL locking issues).

    Pass -Local to run everything natively on Windows Python without WSL2
    (supports MiniZero MCTS/Raw, AClaybrook Gen 6.5 Pure/Search, HiveMind,
    WaffleNN, MCTS, Random, Pass).
#>
param(
    [switch]$Local,
    [int]$MzSims = 50,
    [string]$MzModel = "",
    [string]$Device = "cpu",
    [int]$Port = 17420,
    [string]$Preload = "mz_mcts,gen6_pure"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$DbPath = Join-Path $PSScriptRoot "nnarcade\local.sqlite"
$env:PYTHONPATH = "$RepoRoot;\\wsl.localhost\Ubuntu\home\evan\AClaybrook-galcon"

if ($Local) {
    Write-Host "[start_bridge] Running native Windows local bridge -> $DbPath" -ForegroundColor Cyan
    $argsList = @("-m", "galcon_bot_arena.g3_bridge", "--mode", "local", "--db", $DbPath, "--mz-sims", $MzSims, "--device", $Device, "--preload", $Preload)
    if ($MzModel -ne "") { $argsList += @("--mz-model", $MzModel) }
    & python @argsList
    exit $LASTEXITCODE
}

$WorkerLog = Join-Path $PSScriptRoot "bridge_worker.log"
Write-Host "[start_bridge] Starting WSL2 full-C++ bot worker on 127.0.0.1:$Port (log: $WorkerLog) ..." -ForegroundColor Cyan
$WslArgs = @(
    "-e", "env",
    "PYTHONPATH=/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena:/home/evan/AClaybrook-galcon",
    "/home/evan/miniconda3/envs/lightzero/bin/python3",
    "-u", "-m", "galcon_bot_arena.g3_bridge",
    "--mode", "worker",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--mz-sims", "$MzSims",
    "--device", "$Device",
    "--preload", "$Preload"
)
if ($MzModel -ne "") { $WslArgs += @("--mz-model", $MzModel) }

$workerProc = Start-Process -FilePath "wsl.exe" -ArgumentList $WslArgs -PassThru -WindowStyle Hidden -RedirectStandardOutput $WorkerLog -RedirectStandardError ($WorkerLog + ".err")

try {
    Write-Host "[start_bridge] Starting native Windows SQLite WAL relay -> $DbPath" -ForegroundColor Green
    $env:PYTHONPATH = "$RepoRoot"
    $PyExe = (& python -c "import sys; print(sys.executable)").Trim()
    if (-not $PyExe) { $PyExe = "python" }
    & $PyExe -u -m galcon_bot_arena.g3_bridge --mode relay --db $DbPath --host 127.0.0.1 --port $Port
}
finally {
    Write-Host "[start_bridge] Stopping WSL2 bot worker..." -ForegroundColor Yellow
    if ($workerProc -and !$workerProc.HasExited) {
        Stop-Process -Id $workerProc.Id -Force -ErrorAction SilentlyContinue
    }
    # Ensure child python worker inside WSL is terminated cleanly
    wsl.exe -e bash -lc "pkill -f 'galcon_bot_arena.g3_bridge --mode worker --host 127.0.0.1 --port $Port' 2>/dev/null || true" | Out-Null
}
