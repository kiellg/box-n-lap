# Run the 27 Phase 6B experiments sequentially after checking the common cohort.
$ErrorActionPreference = 'Stop'

Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $planJson = & .\.venv\Scripts\python.exe -u -m src.compare_sequence_lengths --plan
    if ($LASTEXITCODE -ne 0) {
        throw "Sequence-length study preflight failed (exit $LASTEXITCODE)."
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
            '--sequence-length', $run.sequence_length, '--target-history-length', $run.target_history_length,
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
