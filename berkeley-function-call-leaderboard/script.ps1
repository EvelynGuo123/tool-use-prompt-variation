param(
    [switch]$PlanOnly,
    [string]$PythonExe = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pilotVariants = @('original', 'paraphrase', 'information_order', 'sentence_structure')

foreach ($pilotVariant in $pilotVariants) {
    if ($PlanOnly) {
        & $PythonExe -m bfcl_eval.scripts.prompt_pilot --stage plan --variant $pilotVariant
        if ($LASTEXITCODE -ne 0) { throw "Pilot planning failed: $pilotVariant" }
    }
    else {
        & $PythonExe -m bfcl_eval.scripts.prompt_pilot --stage generate --variant $pilotVariant
        if ($LASTEXITCODE -ne 0) { throw "Pilot generation failed: $pilotVariant" }

        & $PythonExe -m bfcl_eval.scripts.prompt_pilot --stage evaluate --variant $pilotVariant
        if ($LASTEXITCODE -ne 0) { throw "Pilot evaluation failed: $pilotVariant" }
    }
}
