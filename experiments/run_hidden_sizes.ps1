# Run the 18 new Phase 6C experiments after verifying the nine width-64 archives.
$ErrorActionPreference = 'Stop'

Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $planJson = & .\.venv\Scripts\python.exe -u -m src.compare_hidden_sizes --plan
    if ($LASTEXITCODE -ne 0) {
        throw "Hidden-size study preflight failed (exit $LASTEXITCODE)."
    }
    $plan = ConvertFrom-Json -InputObject ($planJson -join [Environment]::NewLine)
    foreach ($run in $plan) {
        if ($run.action -eq 'skip') {
            Write-Host "Skipping $($run.experiment_id): completed outputs verified."
            continue
        }
        $trainArgs = @(
            '-u', '-m', 'src.train', '--experiment-id', $run.experiment_id,
            '--architecture', $run.architecture, '--prediction-mode', 'residual',
            '--sequence-length', '5', '--target-history-length', '5', '--hidden-size', $run.hidden_size,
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
