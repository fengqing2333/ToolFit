$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$CacheRoot = Join-Path $RepoRoot ".cache"

$Dirs = @(
    (Join-Path $CacheRoot "uv"),
    (Join-Path $CacheRoot "uv-python"),
    (Join-Path $CacheRoot "hf"),
    (Join-Path $CacheRoot "hf\hub"),
    (Join-Path $CacheRoot "torch")
)
foreach ($Dir in $Dirs) {
    if (-not (Test-Path $Dir)) {
        New-Item -ItemType Directory -Path $Dir -Force | Out-Null
    }
}

$env:UV_CACHE_DIR = Join-Path $CacheRoot "uv"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $CacheRoot "uv-python"
$env:HF_HOME = Join-Path $CacheRoot "hf"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $CacheRoot "hf\hub"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:UV_LINK_MODE = "copy"
