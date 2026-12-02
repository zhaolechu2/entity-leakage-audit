param(
    [string]$Python = "python",
    [string]$FullProjectRoot = ""
)

$ErrorActionPreference = "Stop"
$CodeRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Arguments = @((Join-Path $CodeRoot "run_analysis.py"))
if ($FullProjectRoot) {
    $Arguments += @("--full-project-root", $FullProjectRoot)
}

& $Python @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "Analysis entry point failed with exit code $LASTEXITCODE"
}
