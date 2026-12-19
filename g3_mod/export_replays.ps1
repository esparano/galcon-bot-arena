<#
.SYNOPSIS
    Exports saved Galcon Playtest (nnarcade) replays from g3_mod/nnarcade/local.sqlite
    into the official 20 Hz multi-ship HTML5 replay viewer and opens it in the browser.
.EXAMPLE
    .\g3_mod\export_replays.ps1
    .\g3_mod\export_replays.ps1 -Source auto -Latest 5
    .\g3_mod\export_replays.ps1 -List
#>
param(
    [ValidateSet("saved", "auto", "all")]
    [string]$Source = "saved",
    [string]$Ids = "",
    [int]$Latest = 0,
    [string]$Out = "",
    [switch]$List,
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $repoRoot
try {
    $argsList = @("-m", "galcon_bot_arena.g3_bridge.export_replays", "--source", $Source)
    if ($Ids) {
        $argsList += @("--id", $Ids)
    }
    if ($Latest -gt 0) {
        $argsList += @("--latest", "$Latest")
    }
    if ($Out) {
        $argsList += @("--out", $Out)
    }
    if ($List) {
        $argsList += "--list"
    } elseif (-not $NoOpen) {
        $argsList += "--open"
    }
    py @argsList
} finally {
    Pop-Location
}
