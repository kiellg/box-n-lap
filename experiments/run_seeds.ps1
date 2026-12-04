# Run the twelve additional seed experiments on the verified Phase 5 configuration.
$ErrorActionPreference = 'Stop'

Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $planJson = & .\.venv\Scripts\python.exe -u -m src.compare_seeds --plan
    if ($LASTEXITCODE -ne 0) {
        throw "Seed study preflight failed (exit $LASTEXITCODE)."
    }
    $plan = ConvertFrom-Json -InputObject ($planJson -join [Environment]::NewLine)
    foreach ($run in $plan) {
        if ($run.action -eq 'skip') {
            Write-Host "Skipping $($run.experiment_id): completed outputs verified."
            continue
        }
        $trainArgs = @(
            '-u', '-m', 'src.train', '--experiment-id', $run.experiment_id,
            '--architecture', $run.architecture, '--prediction-mode', $run.prediction_mode,
            '--seed', $run.seed, '--device', $run.device
        )
        if ($run.action -eq 'resume') {
            $trainArgs += '--resume'
        }
        Write-Host "$($run.action) $($run.experiment_id)"
        & .\.venv\Scripts\python.exe @trainArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Experiment $($run.experiment_id) failed (exit $LASTEXITCODE)."
        }
    }
}
finally {
    Pop-Location
}
