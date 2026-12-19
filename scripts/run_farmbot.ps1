$ErrorActionPreference = 'Stop'

& (Join-Path (Split-Path -Parent $PSScriptRoot) 'Farmbot.cmd') @args
exit $LASTEXITCODE
