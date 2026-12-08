param(
    [ValidateSet('plan', 'run', 'evaluate', 'summarize')]
    [string]$Stage = 'plan',
    [ValidatePattern('^[A-Za-z0-9_-]+$')]
    [string]$RunLabel = 'v2_r1',
    [ValidateRange(1, 10)]
    [int]$Repetitions = 1,
    [ValidateSet('openrouter-deepseek-v3.2-FC', 'openrouter-glm-4.7-FC', 'openrouter-gpt-5.1-FC', 'openrouter-claude-sonnet-5.5-FC')]
    [string[]]$Models = @('openrouter-deepseek-v3.2-FC', 'openrouter-glm-4.7-FC', 'openrouter-gpt-5.1-FC', 'openrouter-claude-sonnet-5.5-FC'),
    [ValidateSet('original', 'paraphrase', 'information_order', 'sentence_structure')]
    [string[]]$Variants = @('original', 'paraphrase', 'information_order', 'sentence_structure'),
    [string]$PythonExe = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (@($Models | Select-Object -Unique).Count -ne $Models.Count -or
    @($Variants | Select-Object -Unique).Count -ne $Variants.Count) {
    throw 'Models and Variants must not contain duplicates.'
}
$stages = @($Stage)
if ($Stage -eq 'run') { $stages = @('generate', 'evaluate', 'summarize') }
if ($Stage -eq 'evaluate') { $stages = @('evaluate', 'summarize') }
$count = 7 * $Models.Count * $Variants.Count * $Repetitions
Write-Host "Extension: $count complete conversations; stage=$Stage. Only generate calls models."
for ($rep = 1; $rep -le $Repetitions; $rep++) {
    $label = $RunLabel
    if ($Repetitions -gt 1) { $label = "${RunLabel}_rep$rep" }
    foreach ($variant in $Variants) {
        foreach ($step in $stages) {
            Write-Host "[$label / $variant] $step"
            & $PythonExe -m bfcl_eval.scripts.prompt_pilot --suite extension --stage $step --variant $variant --run-label $label --models @Models
            if ($LASTEXITCODE -ne 0) {
                throw "Extension $step failed: $label / $variant. Inspect the error before continuing."
            }
        }
    }
}
Write-Host 'Results: result/prompt_extension/<label>/<variant>/<model>/'
Write-Host 'Scores: score/prompt_extension/<label>/<variant>/<model>/multi_turn/'
Write-Host 'Diagnostics: result/prompt_extension/<label>/summary/<variant>.json'
