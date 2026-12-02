param(
    [Parameter(Mandatory)]
    [ValidateRange(1, 4)]
    [int]$Week,
    [Parameter(Mandatory)]
    [string]$OutputDir,
    [string]$AssetRoot,
    [switch]$IncludeTrainingWeights
)

$ErrorActionPreference = 'Stop'
$weeklyRoot = Split-Path -Parent $PSScriptRoot
$destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)

if (Test-Path -LiteralPath $destination) {
    $item = Get-Item -LiteralPath $destination -Force
    if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        (Get-ChildItem -LiteralPath $destination -Force | Select-Object -First 1)) {
        throw 'OutputDir must be a new or empty directory.'
    }
}

$layers = @()
$assets = @()
foreach ($number in 1..$Week) {
    $folder = Join-Path $weeklyRoot "week_$number"
    $prefix = $folder.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    if ($destination -eq $folder -or $destination.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Choose an output directory outside the weekly folders.'
    }
    $layer = Join-Path $folder 'files'
    if (-not (Test-Path -LiteralPath $layer -PathType Container)) { throw "Missing week_$number/files." }
    $layers += $layer
    $manifest = Join-Path $folder 'assets.json'
    if (Test-Path -LiteralPath $manifest -PathType Leaf) {
        $assets += @(Get-Content -Raw -LiteralPath $manifest -Encoding UTF8 | ConvertFrom-Json)
    }
}

function Copy-LayerFile([string]$Source, [string]$RelativePath) {
    $target = Join-Path $destination $RelativePath
    [IO.Directory]::CreateDirectory((Split-Path -Parent $target)) | Out-Null
    Copy-Item -LiteralPath $Source -Destination $target -Force
}

$selectedAssets = @($assets | Where-Object { $_.required -or $IncludeTrainingWeights })
$localAssets = @()
if ($AssetRoot) {
    $assetPath = (Resolve-Path -LiteralPath $AssetRoot).Path
    foreach ($asset in $selectedAssets) {
        $relative = $asset.path
        if ($relative -notmatch '^Project_KRR_Zxw/system/(?:ner/output/model|pretrained_model/[a-z0-9_-]+)/[a-z0-9_.-]+$') {
            throw "Invalid model asset path: $relative"
        }
        $source = Join-Path $assetPath $relative
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing model asset: $relative" }
        $hash = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
        if ($hash -ne $asset.sha256) { throw "Model asset hash differs: $relative" }
        $localAssets += @{ Path = $source; Relative = $relative }
    }
}

foreach ($layer in $layers) {
    foreach ($file in Get-ChildItem -LiteralPath $layer -Recurse -File -Force) {
        Copy-LayerFile $file.FullName $file.FullName.Substring($layer.Length + 1)
    }
}
foreach ($asset in $localAssets) { Copy-LayerFile $asset.Path $asset.Relative }

Write-Output "Assembled weeks 1-$Week at $destination"
if (-not $AssetRoot -and $selectedAssets.Count) {
    Write-Output 'Local model weights are listed in assets.json. Run with -AssetRoot to include them.'
}
