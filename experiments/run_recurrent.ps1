# Run the six full controlled experiments sequentially when Phase 5B is authorized.
$ErrorActionPreference = 'Stop'
$experiments = @(
    @('DL01', 'rnn', 'direct'),
    @('DL02', 'lstm', 'direct'),
    @('DL03', 'gru', 'direct'),
    @('DL04', 'rnn', 'residual'),
    @('DL05', 'lstm', 'residual'),
    @('DL06', 'gru', 'residual')
)

Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    foreach ($experiment in $experiments) {
        & .\.venv\Scripts\python.exe -u -m src.train --experiment-id $experiment[0] --architecture $experiment[1] --prediction-mode $experiment[2] --device cuda
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }
}
finally {
    Pop-Location
}
