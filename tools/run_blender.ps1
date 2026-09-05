<#
.SYNOPSIS
  Run a ModelGen script headlessly inside Blender.
.EXAMPLE
  .\tools\run_blender.ps1 scripts\generate_cube.py -- --size 2 --out output
  Set $env:BLENDER to pin a specific blender.exe; otherwise the newest install is used.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)] [string] $Script,
    [Parameter(ValueFromRemainingArguments = $true)] [string[]] $ScriptArgs
)

$blender = $env:BLENDER
if (-not $blender) {
    $blender = Get-ChildItem "C:\Program Files\Blender Foundation\Blender *\blender.exe" -ErrorAction SilentlyContinue |
        Sort-Object { [version]($_.Directory.Name -replace '^Blender ', '') } -Descending |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $blender -or -not (Test-Path $blender)) {
    Write-Error "blender.exe not found. Set `$env:BLENDER to its path."
    exit 1
}

# Strip a leading "--" so callers may write either form.
if ($ScriptArgs -and $ScriptArgs[0] -eq '--') {
    $ScriptArgs = if ($ScriptArgs.Length -gt 1) { $ScriptArgs[1..($ScriptArgs.Length - 1)] } else { @() }
}

Write-Host "Using $blender"
& $blender --background --python $Script -- @ScriptArgs
exit $LASTEXITCODE
