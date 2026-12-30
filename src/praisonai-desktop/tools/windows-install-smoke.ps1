# Install the Windows build, start the app and wait until its engine answers.
# For CI only: it installs and removes the app for the current user.
param(
    [Parameter(Mandatory = $true)][string]$Setup,    # the installer
    [Parameter(Mandatory = $true)][string]$Version,  # expected version, without "v"
    [Parameter(Mandatory = $true)][string]$Python,   # python.exe of a venv with the engine packages
    [int]$TimeoutSeconds = 180
)

$ErrorActionPreference = 'Stop'

if ($env:CI -ne 'true') {
    throw 'This script installs and removes PraisonAI for the current user, so it runs only in CI (CI=true).'
}

$Setup = (Resolve-Path -LiteralPath $Setup).ProviderPath
$Python = (Resolve-Path -LiteralPath $Python).ProviderPath
# The app skips an interpreter outside a venv and quietly tries the next one.
if (-not (Test-Path -LiteralPath (Join-Path (Split-Path (Split-Path $Python)) 'pyvenv.cfg'))) {
    throw "$Python is not the interpreter of a virtual environment."
}

$installDir = Join-Path $env:LOCALAPPDATA 'PraisonAI'
$exe = Join-Path $installDir 'praisonai-desktop.exe'
$uninstaller = Join-Path $installDir 'uninstall.exe'
$uninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\PraisonAI'  # also for another folder
if ((Test-Path -LiteralPath $exe) -or (Test-Path -LiteralPath $uninstallKey)) { throw 'PraisonAI is already installed.' }
if (Get-Process -Name 'praisonai-desktop' -ErrorAction SilentlyContinue) { throw 'PraisonAI is already running.' }

$tempDir = [IO.Path]::GetTempPath()
$dataDir = Join-Path $tempDir "praisonai-smoke-$([guid]::NewGuid())"
$lockFile = Join-Path $dataDir 'engine.lock'
$startupLog = Join-Path $tempDir 'PraisonAI-startup.log'
$app = $null
$enginePid = 0
$exitCode = 1

try {
    New-Item -ItemType Directory -Path $dataDir | Out-Null
    $env:PRAISONAI_DESKTOP_HOME = $dataDir
    $env:PRAISONAI_PYTHON = $Python
    $env:PRAISONAI_ENGINE = $null  # would replace the installed engine

    Write-Host "Installing $Setup"
    $installer = Start-Process $Setup -ArgumentList '/S' -Wait -PassThru
    if ($installer.ExitCode -ne 0) { throw "The installer exited with code $($installer.ExitCode)." }
    # Without it, the app would run the engine of the checkout it was built in.
    if (-not (Test-Path -LiteralPath (Join-Path $installDir 'engine\server.py'))) {
        throw 'The installer did not install the engine.'
    }

    $app = Start-Process $exe -PassThru
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $last = 'nothing was tried'
    while ($exitCode -ne 0) {
        if ($app.HasExited) { throw "The app exited before the engine answered. Last result: $last" }
        if ((Get-Date) -ge $deadline) { throw "No good answer in $TimeoutSeconds seconds. Last result: $last" }
        try {
            $lock = @{}
            foreach ($line in Get-Content -LiteralPath $lockFile -Encoding UTF8) {
                $key, $value = $line -split '=', 2
                $lock[$key] = $value
            }
            $enginePid = [int]$lock['pid']
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$($lock['port'])/health" -TimeoutSec 5
            $last = "ok=$($health.ok) shell_version=$($health.shell_version), expected $Version"
            if ($health.ok -eq $true -and $health.shell_version -eq $Version) { $exitCode = 0 }
        } catch {
            $last = $_.Exception.Message
        }
        if ($exitCode -ne 0) { Start-Sleep -Seconds 1 }
    }
    Write-Host "The engine of PraisonAI $Version answered on port $($lock['port'])."
} catch {
    Write-Host "Smoke test failed: $($_.Exception.Message)"
    foreach ($file in $lockFile, $startupLog) {
        Write-Host "--- $file"
        Get-Content -LiteralPath $file -Tail 100 -ErrorAction SilentlyContinue | Out-Host
    }
} finally {
    # The app first: it starts a new engine when the old one stops.
    if ($app) { Stop-Process -Id $app.Id -Force -ErrorAction SilentlyContinue }
    $engine = if ($enginePid) { Get-Process -Id $enginePid -ErrorAction SilentlyContinue }
    if ($engine.Name -like 'python*') { Stop-Process -Id $enginePid -Force -ErrorAction SilentlyContinue }
    try {
        if (Test-Path -LiteralPath $uninstaller) { Start-Process $uninstaller -ArgumentList '/S' -Wait }
        if (Test-Path -LiteralPath $exe) { Write-Warning 'PraisonAI is still installed.' }
    } catch {
        Write-Warning "The uninstaller did not run: $($_.Exception.Message)"
    }
    Remove-Item -LiteralPath $dataDir -Recurse -Force -ErrorAction SilentlyContinue
}

exit $exitCode
