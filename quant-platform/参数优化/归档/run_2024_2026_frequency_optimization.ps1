param(
  [ValidateSet("SuggestOnly", "VerifyOnly", "Both")]
  [string]$Mode = "SuggestOnly",

  [string]$InputRoot = (Join-Path $PSScriptRoot '..\..\result'),
  [string]$SuggestOutputDir = (Join-Path $PSScriptRoot '..\..\result\ml_suggest_2024_2026_frequency'),
  [string]$VerifyOutputDir = (Join-Path $PSScriptRoot '..\..\result\ml_candidate_verify_2024_2026_frequency'),
  [string]$CandidateCsv = "",

  [int]$CandidateCount = 5000000,
  [int]$TopN = 8000,
  [int]$TopBases = 2200,
  [double]$GlobalRatio = 0.10,
  [ValidateSet("standard", "tight")]
  [string]$LocalMode = "tight",
  [double]$MinScore = 20,
  [int]$ScoreMinTrades = 60,
  [int]$ScoreTargetTrades = 60,
  [int]$ScoreMaxTrades = 120,
  [int]$Seed = 20260630,

  [ValidateSet("lightgbm", "random_forest")]
  [string]$Model = "lightgbm",
  [ValidateSet("gpu", "cpu")]
  [string]$Device = "gpu",
  [int]$Trees = 2600,
  [double]$LearningRate = 0.011,
  [int]$NumLeaves = 91,

  [int]$VerifyLimit = 1000,
  [int]$VerifyBatchSize = 200,
  [int]$VerifyEarlyStopNoImprove = 500,
  [double]$BaselineScore = -999,
  [int]$Workers = 3,
  [string]$StartDate = "2024-01-01",
  [string]$EndDate = "2026-05-13",
  [int]$MinTrades = 60,
  [int]$VerifyTargetTrades = 60,
  [int]$VerifyMaxTrades = 120,
  [int]$TopVerifyN = 100,
  [string]$MinuteParquetRoot = $(if ($env:QUANT_MINUTE_ROOT) { $env:QUANT_MINUTE_ROOT } else { Join-Path $PSScriptRoot '..\data\minute' })
)

$ErrorActionPreference = "Stop"
throw "Archived research launcher. Use research/search.py after G0, G0.5 and G1 pass."

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
  throw "Project venv python not found: $Python"
}

Set-Location $Root
New-Item -ItemType Directory -Force -Path $SuggestOutputDir | Out-Null
New-Item -ItemType Directory -Force -Path $VerifyOutputDir | Out-Null

Write-Host "Root: $Root"
Write-Host "Mode: $Mode"
Write-Host "Training data: $InputRoot"
Write-Host "Suggest output: $SuggestOutputDir"
Write-Host "Verify output: $VerifyOutputDir"
Write-Host "Target: 2024-2026 frequency version, score-min-trades=$ScoreMinTrades, score-target-trades=$ScoreTargetTrades, verify min-trades=$MinTrades"

if ($Mode -eq "SuggestOnly" -or $Mode -eq "Both") {
  $suggestArgs = @(
    "scripts\ml_suggest_divergence2_params.py",
    "--input-root", $InputRoot,
    "--output-dir", $SuggestOutputDir,
    "--candidate-count", [string]$CandidateCount,
    "--top-n", [string]$TopN,
    "--top-bases", [string]$TopBases,
    "--global-ratio", [string]$GlobalRatio,
    "--local-mode", $LocalMode,
    "--model", $Model,
    "--device", $Device,
    "--trees", [string]$Trees,
    "--learning-rate", [string]$LearningRate,
    "--num-leaves", [string]$NumLeaves,
    "--min-score", [string]$MinScore,
    "--score-years", "2024,2025,2026",
    "--score-min-trades", [string]$ScoreMinTrades,
    "--score-target-trades", [string]$ScoreTargetTrades,
    "--score-max-trades", [string]$ScoreMaxTrades,
    "--frequency-relax",
    "--seed", [string]$Seed
  )

  Write-Host ""
  Write-Host "==== ML suggest ===="
  & $Python @suggestArgs
}

if ($Mode -eq "VerifyOnly" -or $Mode -eq "Both") {
  if ([string]::IsNullOrWhiteSpace($CandidateCsv)) {
    $latest = Get-ChildItem -LiteralPath $SuggestOutputDir -Filter "ml_suggest_top_*.csv" -File |
      Sort-Object LastWriteTime -Descending |
      Select-Object -First 1
    if (-not $latest) {
      throw "CandidateCsv not provided and no ml_suggest_top_*.csv found in $SuggestOutputDir"
    }
    $CandidateCsv = $latest.FullName
  }

  $verifyArgs = @(
    "scripts\run_minute_opt_candidates.py",
    "--candidate-csv", $CandidateCsv,
    "--output-dir", $VerifyOutputDir,
    "--limit", [string]$VerifyLimit,
    "--batch-size", [string]$VerifyBatchSize,
    "--early-stop-no-improve", [string]$VerifyEarlyStopNoImprove,
    "--baseline-score", [string]$BaselineScore,
    "--workers", [string]$Workers,
    "--start-date", $StartDate,
    "--end-date", $EndDate,
    "--board", "all",
    "--min-trades", [string]$MinTrades,
    "--target-trades", [string]$VerifyTargetTrades,
    "--max-trades", [string]$VerifyMaxTrades,
    "--top-n", [string]$TopVerifyN,
    "--minute-parquet-root", $MinuteParquetRoot
  )

  Write-Host ""
  Write-Host "==== True minute verify ===="
  Write-Host "CandidateCsv: $CandidateCsv"
  & $Python @verifyArgs
}

Write-Host ""
Write-Host "Done."
