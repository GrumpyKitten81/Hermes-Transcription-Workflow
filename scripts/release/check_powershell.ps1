param([Parameter(Mandatory = $true)][string]$Manifest)
$ErrorActionPreference = 'Stop'
$failed = $false
$files = Get-Content -Raw -Encoding UTF8 $Manifest | ConvertFrom-Json
foreach ($file in $files) {
    $tokens = $null
    $errors = $null
    [void][System.Management.Automation.Language.Parser]::ParseFile(
        [string]$file, [ref]$tokens, [ref]$errors)
    if ($errors.Count -gt 0) {
        Write-Output "FAIL: $file"
        $errors | ForEach-Object { Write-Output $_.Message }
        $failed = $true
    } else {
        Write-Output "OK: $file"
    }
}
if ($failed) { exit 1 }
exit 0
