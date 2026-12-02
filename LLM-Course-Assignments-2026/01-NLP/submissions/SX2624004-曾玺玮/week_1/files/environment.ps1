param(
    [ValidateSet('Start', 'StartOllama', 'StartNeo4j', 'Check', 'Legacy')]
    [string]$Action = 'Check'
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$runtime = Join-Path $root '.runtime'
$envFile = Join-Path $root '.env'

if (-not (Test-Path -LiteralPath $envFile)) {
    $sample = Get-Content -Raw -LiteralPath (Join-Path $root '.env.example')
    $password = [Guid]::NewGuid().ToString('N')
    $sample = $sample -replace '(?m)^KRR_NEO4J_PASSWORD=\r?$', "KRR_NEO4J_PASSWORD=$password"
    Set-Content -LiteralPath $envFile -Value $sample -Encoding Ascii
}

foreach ($line in Get-Content -LiteralPath $envFile) {
    if ($line -match '^([A-Z][A-Z0-9_]*)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
    }
}

foreach ($name in 'OLLAMA_MODELS', 'HF_HOME', 'KRR_EMBEDDING_DIR', 'KRR_CHROMA_PATH', 'KRR_DEEPSEEK_KEY_FILE') {
    $path = [Environment]::GetEnvironmentVariable($name, 'Process')
    if ($path -and -not [IO.Path]::IsPathRooted($path)) {
        $absolute = [IO.Path]::GetFullPath((Join-Path $root $path))
        [Environment]::SetEnvironmentVariable($name, $absolute, 'Process')
    }
}

$logDir = Join-Path $runtime 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Get-RuntimeFile($directory, $name) {
    $base = Join-Path $runtime $directory
    $file = Get-ChildItem -LiteralPath $base -Filter $name -Recurse -File -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $file) { throw "$name is missing under $base" }
    return $file.FullName
}

function Test-LocalPort([int]$port) {
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $client.Connect('127.0.0.1', $port)
        return $true
    } catch [System.Net.Sockets.SocketException] {
        return $false
    } finally {
        $client.Dispose()
    }
}

function Wait-ForPort([int]$port, $process) {
    foreach ($attempt in 1..60) {
        if (Test-LocalPort $port) { return }
        if ($process.HasExited) { break }
        Start-Sleep -Seconds 1
    }
    throw "Port $port did not start. See $logDir."
}

function Start-Ollama {
    if (Test-LocalPort 11434) {
        Write-Output 'Ollama port 11434 is already listening.'
        return
    }
    $ollama = Get-RuntimeFile 'ollama' 'ollama.exe'
    New-Item -ItemType Directory -Force -Path $env:OLLAMA_MODELS | Out-Null
    $process = Start-Process -FilePath $ollama -ArgumentList 'serve' -WindowStyle Hidden -PassThru `
        -WorkingDirectory (Split-Path $ollama) -RedirectStandardOutput (Join-Path $logDir 'ollama.out.log') `
        -RedirectStandardError (Join-Path $logDir 'ollama.err.log')
    Wait-ForPort 11434 $process
    Write-Output "Ollama listening on 127.0.0.1:11434 (PID $($process.Id))."
}

function Start-Neo4j {
    if (Test-LocalPort 7687) {
        Write-Output 'Neo4j port 7687 is already listening.'
        return
    }
    $java = Get-RuntimeFile 'java' 'java.exe'
    $neo4j = Get-RuntimeFile 'neo4j' 'neo4j.bat'
    $env:JAVA_HOME = Split-Path (Split-Path $java)
    $env:NEO4J_HOME = Split-Path (Split-Path $neo4j)
    $env:NEO4J_CONF = Join-Path $env:NEO4J_HOME 'conf'
    $initialized = Join-Path $env:NEO4J_HOME '.krr-initialized'
    if (-not (Test-Path -LiteralPath $initialized)) {
        if (-not $env:KRR_NEO4J_PASSWORD) { throw 'Set KRR_NEO4J_PASSWORD in .env.' }
        $admin = Join-Path (Split-Path $neo4j) 'neo4j-admin.bat'
        & $admin dbms set-initial-password -- $env:KRR_NEO4J_PASSWORD
        if ($LASTEXITCODE -ne 0) { throw 'Neo4j password initialization failed.' }
        New-Item -ItemType File -Path $initialized | Out-Null
    }
    $command = '/d /c ""{0}" console"' -f $neo4j
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList $command -WindowStyle Hidden -PassThru `
        -WorkingDirectory $env:NEO4J_HOME -RedirectStandardOutput (Join-Path $logDir 'neo4j.out.log') `
        -RedirectStandardError (Join-Path $logDir 'neo4j.err.log')
    Wait-ForPort 7687 $process
    Write-Output "Neo4j listening on 127.0.0.1:7687 (PID $($process.Id))."
}

switch ($Action) {
    'Start' { Start-Ollama; Start-Neo4j }
    'StartOllama' { Start-Ollama }
    'StartNeo4j' { Start-Neo4j }
    'Check' {
        foreach ($folder in '.venv', '.venv-legacy') {
            $python = Join-Path $root "$folder\Scripts\python.exe"
            if (-not (Test-Path -LiteralPath $python)) { throw "$folder is missing." }
            Write-Output "${folder}: $(& $python --version)"
        }
        $tags = Invoke-RestMethod -Uri "$env:KRR_OLLAMA_URL/api/tags" -TimeoutSec 5
        $installed = @($tags.models | ForEach-Object { $_.name })
        Write-Output "Ollama models: $($installed -join ', ')"
        if ($env:KRR_OLLAMA_MODEL -notin $installed) {
            throw "Configured Ollama model is missing: $env:KRR_OLLAMA_MODEL"
        }
        if ($env:KRR_LEGACY_PROVIDER -eq 'deepseek') {
            $keyFile = Get-Item -LiteralPath $env:KRR_DEEPSEEK_KEY_FILE -ErrorAction SilentlyContinue
            if ($keyFile -and -not $keyFile.PSIsContainer -and $keyFile.Length -gt 0) {
                Write-Output "DeepSeek key file found. Configured model: $env:KRR_DEEPSEEK_MODEL"
            } else {
                Write-Warning 'DeepSeek API key file is missing or empty. Set KRR_DEEPSEEK_KEY_FILE in .env.'
            }
        }
        if (-not (Test-Path -LiteralPath (Join-Path $env:KRR_EMBEDDING_DIR 'model.safetensors'))) {
            throw 'The local embedding model is missing.'
        }
        $python = Join-Path $root '.venv\Scripts\python.exe'
        & $python -c "import os; from neo4j import GraphDatabase; driver = GraphDatabase.driver('bolt://' + os.environ['KRR_NEO4J_HOST'] + ':' + os.environ['KRR_NEO4J_PORT'], auth=(os.environ['KRR_NEO4J_USER'], os.environ['KRR_NEO4J_PASSWORD'])); driver.verify_connectivity(); driver.close(); print('Neo4j Bolt authentication verified.')"
        if ($LASTEXITCODE -ne 0) { throw 'Neo4j check failed.' }
    }
    'Legacy' {
        $python = Join-Path $root '.venv-legacy\Scripts\python.exe'
        Push-Location (Join-Path $root 'Project_KRR_Zxw\system')
        try {
            & $python -m flask --app app run --host 127.0.0.1 --port 5000
            if ($LASTEXITCODE -ne 0) { throw 'Legacy Flask startup failed.' }
        } finally {
            Pop-Location
        }
    }
}
