param(
    [ValidateSet('Start', 'Stop', 'Restart', 'Status')]
    [string]$Action = 'Status',
    [string]$Python
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$HomeDir = Join-Path ([IO.Path]::GetTempPath()) 'llm-autopilot-local'
$State = Join-Path $HomeDir 'session.json'
$Frontend = 'http://127.0.0.1:4174'
$Backend = 'http://127.0.0.1:8764'

function Test-LocalPort([int]$Port) {
    $socket = [Net.Sockets.TcpClient]::new()
    try {
        return $socket.ConnectAsync('127.0.0.1', $Port).Wait(300) -and $socket.Connected
    } catch {
        return $false
    } finally {
        $socket.Dispose()
    }
}

function Get-Run {
    if (Test-Path -LiteralPath $State -PathType Leaf) {
        return Get-Content -LiteralPath $State -Raw | ConvertFrom-Json
    }
}

function Stop-Local {
    $run = Get-Run
    if (!$run) { return }
    $directory = [IO.Path]::GetFullPath([string]$run.directory)
    $parent = Split-Path -Parent $directory
    if ($parent -ne $HomeDir -or (Split-Path -Leaf $directory) -notmatch '^run-[0-9a-f]{32}$') {
        throw 'The recorded fixture directory is invalid.'
    }
    if (Test-Path -LiteralPath $directory -PathType Container) {
        [IO.File]::WriteAllText((Join-Path $directory 'stop'), '')
    }
    $web = Get-Process -Id $run.web_pid -ErrorAction SilentlyContinue
    if ($web -and $web.ProcessName -eq 'node' -and $web.StartTime.ToUniversalTime().Ticks.ToString() -eq $run.web_started) {
        Stop-Process -Id $web.Id
    }
    $launcher = Get-Process -Id $run.api_pid -ErrorAction SilentlyContinue
    if ($launcher -and $launcher.ProcessName -eq 'python' -and $launcher.StartTime.ToUniversalTime().Ticks.ToString() -eq $run.api_started) {
        if (!$launcher.WaitForExit(15000)) { throw 'The backend did not finish its graceful stop within 15 seconds.' }
    }
    if ((Test-LocalPort 8764) -or (Test-LocalPort 4174)) { throw 'A local port is still occupied. No unrelated process was stopped.' }
    Remove-Item -LiteralPath $State
    Write-Output 'Local fixture stopped.'
}

function Show-Local {
    $run = Get-Run
    $ready = $null
    $webReady = $false
    try { $ready = Invoke-RestMethod "$Backend/__manual/ready" -TimeoutSec 3 -NoProxy } catch { }
    try { $webReady = (Invoke-WebRequest "$Frontend/connect" -TimeoutSec 3 -NoProxy).StatusCode -eq 200 } catch { }
    [pscustomobject]@{
        Frontend = $Frontend; Backend = $Backend; Swagger = "$Backend/docs"
        FrontendReady = $webReady; BackendReady = [bool]$ready.ready; Alembic = $ready.alembic
        SessionDirectory = $run.directory; BackendProcess = $run.api_pid; FrontendProcess = $run.web_pid
    }
}

function Start-Local {
    if ((Test-LocalPort 8764) -or (Test-LocalPort 4174)) { throw 'A local fixture port is already occupied. Use Status or Stop first.' }
    if (!$Python -or !(Test-Path -LiteralPath $Python -PathType Leaf)) {
        throw 'Set -Python to the isolated package environment.'
    }
    $Node = (Get-Command node.exe).Source
    $frontendDir = Join-Path $RepoRoot 'frontend'
    $vite = Join-Path $frontendDir 'node_modules\vite\bin\vite.js'
    if (!(Test-Path -LiteralPath $vite -PathType Leaf)) { throw 'Install the locked frontend dependencies with npm ci --prefix frontend.' }
    if (Get-ChildItem -LiteralPath $frontendDir -Force -File | Where-Object { $_.Name -match '^\.env($|\.)' }) {
        throw 'Use a clean frontend copy without .env files for the disposable fixture.'
    }
    $Assets = Join-Path ([IO.Path]::GetTempPath()) 'autopilot-local-assets\package'
    if (!(Test-Path -LiteralPath (Join-Path $Assets 'swagger-ui-bundle.js') -PathType Leaf) -or
        !(Test-Path -LiteralPath (Join-Path $Assets 'swagger-ui.css') -PathType Leaf)) {
        throw 'Prepare the pinned local Swagger assets as documented in the manual test report.'
    }

    $directory = Join-Path $HomeDir ('run-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    $OperatorSid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    & icacls.exe $directory /inheritance:r /grant:r "*${OperatorSid}:(OI)(CI)F" '*S-1-5-18:(OI)(CI)F' | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Could not restrict access to the disposable credential directory.' }
    $environment = @{
        ENVIRONMENT = 'testing'; DEBUG = 'false'; PROJECT_ROOT = $RepoRoot; PYTHONPATH = $null
        OPENAI_API_KEY = $null; ANTHROPIC_API_KEY = $null; GEMINI_API_KEY = $null; GOOGLE_API_KEY = $null
        OPENAI_BASE_URL = $null; OTEL_EXPORTER_OTLP_ENDPOINT = $null
        OMP_NUM_THREADS = '1'; OPENBLAS_NUM_THREADS = '1'; MKL_NUM_THREADS = '1'; PYTHONDONTWRITEBYTECODE = '1'
    }
    $entry = Join-Path $PSScriptRoot 'run_local_console.py'
    $api = Start-Process -FilePath $Python -ArgumentList @(
        '-E', '-B', ('"{0}"' -f $entry), '--directory', ('"{0}"' -f $directory),
        '--swagger-assets', ('"{0}"' -f $Assets), '--port', '8764'
    ) -WorkingDirectory $directory -Environment $environment -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $directory 'backend.stdout.log') `
        -RedirectStandardError (Join-Path $directory 'backend.stderr.log')
    $run = @{
        directory = $directory; api_pid = $api.Id
        api_started = $api.StartTime.ToUniversalTime().Ticks.ToString()
    }
    try {
        $web = Start-Process -FilePath $Node -ArgumentList @(
            ('"{0}"' -f $vite), '--host', '127.0.0.1', '--port', '4174', '--strictPort'
        ) -WorkingDirectory $frontendDir -Environment @{ B24_BACKEND_URL = $Backend } -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $directory 'frontend.stdout.log') `
            -RedirectStandardError (Join-Path $directory 'frontend.stderr.log')
        $run.web_pid = $web.Id
        $run.web_started = $web.StartTime.ToUniversalTime().Ticks.ToString()
        $run | ConvertTo-Json | Set-Content -LiteralPath $State -Encoding utf8
        $deadline = (Get-Date).AddSeconds(100)
        do {
            if ($api.HasExited -or $web.HasExited) { throw "A fixture process exited. See its logs under $directory." }
            $status = Show-Local
            if ($status.BackendReady -and $status.FrontendReady) { return $status }
            Start-Sleep -Milliseconds 700
        } while ((Get-Date) -lt $deadline)
        throw "Local startup timed out. See logs under $directory."
    } catch {
        if (Test-Path -LiteralPath $State) { Stop-Local } else { [IO.File]::WriteAllText((Join-Path $directory 'stop'), '') }
        throw
    }
}

switch ($Action) {
    'Start' { Start-Local }
    'Stop' { Stop-Local }
    'Restart' { Stop-Local; Start-Local }
    'Status' { Show-Local }
}
