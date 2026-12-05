param(
    [switch]$PlanOnly,
    [switch]$EvaluateOnly,
    [ValidatePattern('^[A-Za-z0-9_-]+$')]
    [string]$RunLabel = 'r1',
    [string]$PythonExe = 'python'
)

$ErrorActionPreference = 'Stop'
if ($PlanOnly -and $EvaluateOnly) {
    throw 'Choose either -PlanOnly or -EvaluateOnly.'
}

Set-Location -LiteralPath $PSScriptRoot
$pilotModels = @('openrouter-gpt-5.1-FC', 'openrouter-claude-sonnet-5.5-FC')
$pilotVariants = @('original', 'paraphrase', 'information_order', 'sentence_structure')
$pilotStages = @('generate', 'evaluate')
if ($PlanOnly) { $pilotStages = @('plan') }
if ($EvaluateOnly) { $pilotStages = @('evaluate') }

# Each variant/stage runs in a fresh Python process to isolate BFCL's simulator.
# With r1, these models are added alongside the existing DeepSeek/GLM results.
# Matching saved generations are reused; choose a new label for an independent run.
Write-Host "GPT/Claude pilot: run=$RunLabel; 3 tasks x 4 versions x 2 models = 24 conversations."
foreach ($pilotVariant in $pilotVariants) {
    foreach ($pilotStage in $pilotStages) {
        Write-Host "[$RunLabel / $pilotVariant] $pilotStage"
        & $PythonExe -m bfcl_eval.scripts.prompt_pilot --stage $pilotStage --variant $pilotVariant --run-label $RunLabel --models @pilotModels
        if ($LASTEXITCODE -ne 0) {
            throw "Pilot $pilotStage failed: $pilotVariant (run $RunLabel). Inspect the error before continuing."
        }
    }
}

Write-Host "Results: result/prompt_pilot/$RunLabel/<variant>/<model>/"
Write-Host "Scores:  score/prompt_pilot/$RunLabel/<variant>/<model>/multi_turn/"
