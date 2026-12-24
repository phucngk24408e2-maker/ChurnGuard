$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Invoke-CheckedCommand {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed. Stopping." }
}
Get-Command git,gh | Out-Null
gh auth status --hostname github.com
if ($LASTEXITCODE -ne 0) { Invoke-CheckedCommand gh @('auth','login','--hostname','github.com','--web','--git-protocol','https') }
if (-not (Test-Path '.git')) {
    Invoke-CheckedCommand git @('init','-b','main')
    Invoke-CheckedCommand git @('add','--','.github/workflows/test.yml','.streamlit/config.toml','.dockerignore','.gitignore','app.py','core.py','validation.py','external.py','portable.py','tests/test_protocol.py','reports/transfer.json','reports/transfer11.json','reports/portable.json','ecommerce.py','reports/ecommerce.json','orbit.html','reports/metrics.json','README.md','Dockerfile','tests/test_app.py','tests/test_ui.py','requirements.txt','run.bat','publish.ps1')
    Invoke-CheckedCommand git @('-c','user.name=ChurnGuard','-c','user.email=churnguard@example.invalid','commit','-m','Build ChurnGuard dashboard and training pipeline')
}
if (git remote) { throw 'Remote already configured. No changes made.' }
Invoke-CheckedCommand gh @('repo','create','ChurnGuard','--private','--source=.','--remote=origin','--push')
