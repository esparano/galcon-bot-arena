<#
.SYNOPSIS
    Packages a 100% self-contained pure-VEX Galcon Playtest mod zip (matching
    Waffle's galcon_nn_mod zip layout) with bridge-only UI options hidden.
#>
param(
    [string]$OutZip = "C:\Users\Evan\Downloads\galcon_bot_arena_mod.zip",
    [string]$RootName = "galcon_bot_arena_mod",
    [string]$Vexigo = "C:\Program Files (x86)\Steam\steamapps\common\Galcon Playtest\mods\vexigo.exe",
    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"
$srcRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$tmpBase = Join-Path ([System.IO.Path]::GetTempPath()) ("gba_mod_pkg_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
$stage = Join-Path $tmpBase $RootName

try {
    New-Item -ItemType Directory -Path $stage -Force | Out-Null

    # Exact minimal file list (mirrors galcon_nn_mod zip; excludes local.sqlite*, logs, *_test.vex, dev, nibbles, start_bridge.ps1)
    $files = @(
        "PLAY.txt",
        "vex.mod",
        "bridge/bridge.vex",
        "classic/common.vex",
        "classic/glue.vex",
        "classic/sparky.vex",
        "classic/sparkyn.vex",
        "classic/waffle.vex",
        "galcon/galcon.vex",
        "grid/grid.vex",
        "grid/style.vex",
        "hello/hello.vex",
        "planets/styles/styles.vex",
        "nn/nn.vex",
        "nn/nnbot.vex",
        "nn/nnw.vex",
        "nn/nnw_stubs.vex",
        "mznet/mznet.vex",
        "mznet/mzbot.vex",
        "mznet/mzw.vex",
        "mznet/mzw_0100.vex",
        "mznet/mzw_080w.vex",
        "gen87dsoup3/gen87dsoup3.vex",
        "gen87dsoup3/gen87dsoup3bot.vex",
        "gen87dsoup3/gen87dsoup3w.vex",
        "nnarcade/nnarcade.vex",
        "nnarcade/record.vex",
        "nnarcade/README.txt"
    )

    foreach ($rel in $files) {
        $src = Join-Path $srcRoot $rel
        if (-not (Test-Path $src)) {
            throw "Missing required mod file: $src"
        }
        $dst = Join-Path $stage $rel
        $dstDir = Split-Path -Parent $dst
        if (-not (Test-Path $dstDir)) {
            New-Item -ItemType Directory -Path $dstDir -Force | Out-Null
        }
        Copy-Item -Path $src -Destination $dst -Force
    }

    # Ensure bridge-only UI options are hidden in the standalone zip
    $nnarcadePath = Join-Path $stage "nnarcade\nnarcade.vex"
    $raw = Get-Content -Path $nnarcadePath -Raw
    if ($raw -notmatch "EnableBridgeUI = (true|false)") {
        throw "Could not find 'EnableBridgeUI = true|false' in nnarcade.vex"
    }
    $patched = $raw -replace "EnableBridgeUI = true", "EnableBridgeUI = false"
    [System.IO.File]::WriteAllText($nnarcadePath, $patched, (New-Object System.Text.UTF8Encoding($false)))

    # Scrub internal bridge/dev notes from staged nnarcade/README.txt
    $readmePath = Join-Path $stage "nnarcade\README.txt"
    $readmeRaw = Get-Content -Path $readmePath -Raw
    $readmeRaw = $readmeRaw -replace "Standalone Pure-VEX Neural Nets \(no external bridge required; needs Galcon Playtest v0\.0\.58\+\):", "Included Neural Nets (needs Galcon Playtest v0.0.58+):"
    $readmeRaw = $readmeRaw -replace "(?ms)Classic & Optional SQLite Bridge Bots \(run g3_mod/start_bridge\.ps1\):\r?\n- WAFFLE, SPARKY, SPARKY\+ \(classic heuristics\)\r?\n- GZ BRIDGE[^\r\n]*", "Classic Bots:`n- WAFFLE, SPARKY, SPARKY+ (classic Galcon 2 heuristics)"
    [System.IO.File]::WriteAllText($readmePath, $readmeRaw, (New-Object System.Text.UTF8Encoding($false)))

    # Guard: ensure staged user-facing docs contain zero bridge/arena/dev script mentions
    foreach ($doc in @((Join-Path $stage "PLAY.txt"), $readmePath)) {
        $txt = Get-Content -Path $doc -Raw
        if ($txt -match "(?i)GZ BRIDGE|HIVEMIND|ARENA BOT|start_bridge|export_replays") {
            throw "Leaked internal bridge/dev reference in staged doc: $doc"
        }
    }

    # Verify the exact staged standalone mod compiles and passes tests with EnableBridgeUI = false
    if (-not $SkipVerify -and (Test-Path $Vexigo)) {
        $tmpTest = Join-Path $stage "nnarcade\_pkg_verify_test.vex"
        $testSrc = @'
package nnarcade

import (
	"galcon"
	"gen87dsoup3"
	"mznet"
	"nn"
)

func verifyStandaloneSide(side int, ticks int, dt float) {
	R = Room{Set: true, Tab: TabPlayers, NPlanets: 20, LimitMin: 3, Blue: SideYou, Red: side, Speed: 1, Countdown: 0, ProdMin: 15, ProdMax: 100, CostMin: 0, CostMax: 50, HomeShips: 100, RedHome: 100, BlueAPM: 240, RedAPM: 240, SpacingPct: 100, SizePct: 100, WidePct: 100, T: 10.0}
	R.NextSeed, R.HasNextSeed = 202, true
	startGalcon()
	if isNet(side) {
		for !nn.Ready() { nn.Init(50000) }
		NNReady = true
	}
	if isMz0100Side(side) {
		for !mznet.ReadyModel(mznet.Model0100) { mznet.InitModel(mznet.Model0100, 50000) }
		MZ0100Ready = true
	}
	if isMz090Side(side) {
		for !mznet.ReadyModel(mznet.Model090) { mznet.InitModel(mznet.Model090, 50000) }
		MZ090Ready = true
	}
	if isMz080wSide(side) {
		for !mznet.ReadyModel(mznet.Model080W) { mznet.InitModel(mznet.Model080W, 50000) }
		MZ080WReady = true
	}
	if isHydraSide(side) {
		for !gen87dsoup3.Ready() { gen87dsoup3.Init(50000) }
		HydraReady = true
	}
	for i := 0; i < ticks; i++ {
		R.T += dt
		tickGalcon()
	}
	nf := 0
	for _, it := range galcon.Items {
		if it.Type == galcon.TypeFleet && it.Owner == Bot { nf++ }
	}
	if nf == 0 {
		panic("standalone bot launched 0 fleets: " + SideLabel(side))
	}
	println("standalone zip verify OK:", SideLabel(side), "fleets=", nf)
}

func testStandalonePackageMenuAndWaffle() {
	if EnableBridgeUI {
		panic("expected EnableBridgeUI=false in standalone package")
	}
	for _, s := range menuSides(true) {
		if isBridgeSide(s) {
			panic("bridge side exposed in blue menu: " + SideLabel(s))
		}
	}
	for _, s := range menuSides(false) {
		if isBridgeSide(s) {
			panic("bridge side exposed in red menu: " + SideLabel(s))
		}
	}
	if sideOf("mzmcts", SideNet) != SideNet || sideOf("hivemind", SideNet) != SideNet || sideOf("arena", SideNet) != SideNet {
		panic("sideOf did not guard bridge sides")
	}
	// Render both menu tabs cleanly with EnableBridgeUI=false
	R = Room{Set: true, Tab: TabPlayers, NPlanets: 20, LimitMin: 3, Blue: SideYou, Red: SideNet, Speed: 1, Countdown: 3, ProdMin: 15, ProdMax: 100, CostMin: 0, CostMax: 50, HomeShips: 100, RedHome: 100, BlueAPM: 240, RedAPM: 240, SpacingPct: 100, SizePct: 100, WidePct: 100, T: 10.0}
	showMenu()
	R.Tab = TabMap
	showMenu()
	verifyStandaloneSide(SideNet, 30, 0.05)
}

func testStandalonePackageGalconZero0100() {
	for _, side := range []int{SideMz0100Pure, SideMz0100Ponder} {
		verifyStandaloneSide(side, 30, 0.05)
	}
}

func testStandalonePackageGalconZero() {
	for _, side := range []int{SideMzPure, SideMz50ms, SideMzWafflePure, SideMzWafflePonder} {
		verifyStandaloneSide(side, 30, 0.05)
	}
}

func testStandalonePackageHydra() {
	verifyStandaloneSide(SideHydra, 30, 0.05)
}
'@
        [System.IO.File]::WriteAllText($tmpTest, $testSrc, (New-Object System.Text.UTF8Encoding($false)))
        try {
            Push-Location $stage
            & $Vexigo test nnarcade
            if ($LASTEXITCODE -ne 0) {
                throw "vexigo test failed on staged standalone mod (exit $LASTEXITCODE)"
            }
            Pop-Location
        } finally {
            Remove-Item -Path $tmpTest -Force -ErrorAction SilentlyContinue
            Get-ChildItem -Path $stage -Recurse -Filter "local.sqlite*" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
        }
    }

    # Build zip with POSIX forward-slash entry paths so it extracts cleanly on Windows, macOS, and Linux
    $outDir = Split-Path -Parent $OutZip
    if ($outDir -and -not (Test-Path $outDir)) {
        New-Item -ItemType Directory -Path $outDir -Force | Out-Null
    }
    if (Test-Path $OutZip) {
        Remove-Item -Path $OutZip -Force
    }
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [System.IO.Compression.ZipFile]::Open($OutZip, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($rel in $files) {
            $srcFile = Join-Path $stage $rel
            $entryName = ($RootName + "/" + ($rel -replace "\\", "/"))
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $srcFile, $entryName, [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
        }
    } finally {
        $zip.Dispose()
    }

    $info = Get-Item $OutZip
    Write-Host ("Packaged standalone mod: {0} ({1:N2} MB, {2} files)" -f $info.FullName, ($info.Length / 1MB), $files.Count)
} finally {
    Remove-Item -Path $tmpBase -Recurse -Force -ErrorAction SilentlyContinue
}
