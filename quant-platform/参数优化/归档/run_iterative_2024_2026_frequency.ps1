param(
  [int]$Rounds = 3,
  [string]$InputRoot = (Join-Path $PSScriptRoot '..\..\result'),
  [string]$SuggestOutputRoot = (Join-Path $PSScriptRoot '..\..\result\ml_suggest_2024_2026_auto'),
  [string]$VerifyOutputRoot = (Join-Path $PSScriptRoot '..\..\result\ml_candidate_verify_2024_2026_auto'),
  [int]$CandidateCount = 5000000,
  [int]$TopN = 8000,
  [int]$VerifyLimit = 1000,
  [int]$VerifyBatchSize = 200,
  [int]$VerifyEarlyStopNoImprove = 0,
  [int]$Workers = 3,
  [int]$SeedStart = 20260701,
  [string]$StartDate = "2024-01-01",
  [string]$EndDate = "2026-05-13",
  [string]$MinuteParquetRoot = $(if ($env:QUANT_MINUTE_ROOT) { $env:QUANT_MINUTE_ROOT } else { Join-Path $PSScriptRoot '..\data\minute' }),
  [int]$MinuteCacheMaxSymbolDays = 5000,
  [ValidateSet("static", "scheduled")]
  [string]$ProfileMode = "static",
  [switch]$AllowSeen,
  [switch]$SaveAll
)

$ErrorActionPreference = "Stop"
throw "Archived research launcher. Use research/search.py after G0, G0.5 and G1 pass."

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
  throw "Project venv python not found: $Python"
}

function Get-BestScore {
  param([string]$RootPath)
  $best = -999.0
  if (-not (Test-Path -LiteralPath $RootPath)) {
    return $best
  }
  Get-ChildItem -LiteralPath $RootPath -Recurse -Filter "*.csv" -File | ForEach-Object {
    try {
      Import-Csv -LiteralPath $_.FullName | ForEach-Object {
        if ($null -ne $_.score -and "$($_.score)".Trim() -ne "") {
          $value = [double]$_.score
          if ($value -gt $best) {
            $best = $value
          }
        }
      }
    } catch {
      Write-Host "Skip unreadable csv: $($_.FullName)"
    }
  }
  return $best
}

function Get-LatestSuggestCsv {
  param([string]$Dir)
  $latest = Get-ChildItem -LiteralPath $Dir -Filter "ml_suggest_top_*.csv" -File |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
  if (-not $latest) {
    throw "No ml_suggest_top_*.csv found in $Dir"
  }
  return $latest.FullName
}

function Copy-VerifyFeedback {
  param(
    [string]$VerifyDir,
    [string]$FeedbackDir,
    [int]$Round
  )
  New-Item -ItemType Directory -Force -Path $FeedbackDir | Out-Null
  $files = Get-ChildItem -LiteralPath $VerifyDir -Filter "ml_candidate_verify_*.csv" -File |
    Where-Object { $_.Name -notlike "*_yearly_top_*" }
  foreach ($file in $files) {
    $target = Join-Path $FeedbackDir ("round_{0:D2}_{1}" -f $Round, $file.Name)
    Copy-Item -LiteralPath $file.FullName -Destination $target -Force
  }
}

function Save-RoundBest {
  param(
    [string]$VerifyDir,
    [int]$Round,
    [string]$OutPath
  )
  $latestTop = Get-ChildItem -LiteralPath $VerifyDir -Filter "ml_candidate_verify_top_*.csv" -File |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
  if (-not $latestTop) {
    return $null
  }
  $rows = Import-Csv -LiteralPath $latestTop.FullName
  if (-not $rows -or $rows.Count -le 0) {
    return $null
  }
  $best = $rows | Sort-Object { [double]$_.score } -Descending | Select-Object -First 1
  $paramNames = @(
    "max_positions", "hold_days", "stop_loss", "min_price", "max_price",
    "min_turnover", "max_turnover", "day1_min_volume_ratio", "day1_max_volume_ratio",
    "range_min_amplitude_30", "range_min_return_20", "day2_min_pct_chg",
    "day2_max_pct_chg", "day2_max_volume_ratio", "day2_min_close_position",
    "day2_max_upper_shadow", "day2_min_close_vs_day1_close",
    "entry_min_open_gap_pct_chg", "entry_max_open_gap_pct_chg",
    "entry_min_high_from_open_pct_chg"
  )
  $params = [ordered]@{}
  foreach ($name in $paramNames) {
    $params[$name] = $best.$name
  }
  $payload = [ordered]@{
    round = $Round
    source_csv = $latestTop.FullName
    score = [double]$best.score
    predicted_score = $best.predicted_score
    all_trade_count = $best.all_trade_count
    all_annual_return = $best.all_annual_return
    all_cumulative_return = $best.all_cumulative_return
    all_max_drawdown = $best.all_max_drawdown
    all_win_rate = $best.all_win_rate
    all_avg_trade_return = $best.all_avg_trade_return
    params = $params
  }
  $payload | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $OutPath -Encoding UTF8
  return $payload
}

$profiles = @(
  @{ TopBases = 2200; GlobalRatio = 0.10; MinScore = 20; Trees = 2600; LearningRate = 0.0110; NumLeaves = 91; ScoreMinTrades = 60; ScoreTargetTrades = 60; ScoreMaxTrades = 120 },
  @{ TopBases = 2500; GlobalRatio = 0.08; MinScore = 25; Trees = 2800; LearningRate = 0.0100; NumLeaves = 91; ScoreMinTrades = 60; ScoreTargetTrades = 60; ScoreMaxTrades = 120 },
  @{ TopBases = 3000; GlobalRatio = 0.06; MinScore = 30; Trees = 3000; LearningRate = 0.0090; NumLeaves = 91; ScoreMinTrades = 60; ScoreTargetTrades = 60; ScoreMaxTrades = 120 },
  @{ TopBases = 3500; GlobalRatio = 0.06; MinScore = 35; Trees = 3200; LearningRate = 0.0085; NumLeaves = 127; ScoreMinTrades = 60; ScoreTargetTrades = 60; ScoreMaxTrades = 120 },
  @{ TopBases = 4000; GlobalRatio = 0.05; MinScore = 35; Trees = 3400; LearningRate = 0.0080; NumLeaves = 127; ScoreMinTrades = 60; ScoreTargetTrades = 60; ScoreMaxTrades = 120 }
)

Set-Location $Root
New-Item -ItemType Directory -Force -Path $SuggestOutputRoot | Out-Null
New-Item -ItemType Directory -Force -Path $VerifyOutputRoot | Out-Null
$FeedbackDir = Join-Path $InputRoot "_auto_training_feedback"
New-Item -ItemType Directory -Force -Path $FeedbackDir | Out-Null
$summaryPath = Join-Path $VerifyOutputRoot ("iterative_summary_{0}.csv" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
$summaryRows = @()

Write-Host "Root: $Root"
Write-Host "InputRoot: $InputRoot"
Write-Host "FeedbackDir: $FeedbackDir"
Write-Host "Rounds: $Rounds"
Write-Host "ProfileMode: $ProfileMode"

for ($round = 1; $round -le $Rounds; $round++) {
  if ($ProfileMode -eq "static") {
    $profile = $profiles[0]
  } else {
    $profile = $profiles[[Math]::Min($round - 1, $profiles.Count - 1)]
  }
  $seed = $SeedStart + $round - 1
  $roundName = "round_{0:D2}_seed_{1}" -f $round, $seed
  $suggestDir = Join-Path $SuggestOutputRoot $roundName
  $verifyDir = Join-Path $VerifyOutputRoot $roundName
  New-Item -ItemType Directory -Force -Path $suggestDir | Out-Null
  New-Item -ItemType Directory -Force -Path $verifyDir | Out-Null

  $baseline = Get-BestScore -RootPath $InputRoot
  Write-Host ""
  Write-Host "================ Round $round / $Rounds ================"
  Write-Host "Baseline best score: $baseline"
  Write-Host "Profile: topBases=$($profile.TopBases) globalRatio=$($profile.GlobalRatio) minScore=$($profile.MinScore) trees=$($profile.Trees) lr=$($profile.LearningRate) leaves=$($profile.NumLeaves)"

  $suggestArgs = @(
    "scripts\ml_suggest_divergence2_params.py",
    "--input-root", $InputRoot,
    "--output-dir", $suggestDir,
    "--candidate-count", [string]$CandidateCount,
    "--top-n", [string]$TopN,
    "--top-bases", [string]$profile.TopBases,
    "--global-ratio", [string]$profile.GlobalRatio,
    "--local-mode", "tight",
    "--model", "lightgbm",
    "--device", "gpu",
    "--trees", [string]$profile.Trees,
    "--learning-rate", [string]$profile.LearningRate,
    "--num-leaves", [string]$profile.NumLeaves,
    "--min-score", [string]$profile.MinScore,
    "--score-years", "2024,2025,2026",
    "--score-min-trades", [string]$profile.ScoreMinTrades,
    "--score-target-trades", [string]$profile.ScoreTargetTrades,
    "--score-max-trades", [string]$profile.ScoreMaxTrades,
    "--frequency-relax",
    "--seed", [string]$seed
  )
  if ($AllowSeen) {
    $suggestArgs += "--allow-seen"
  }
  if ($SaveAll) {
    $suggestArgs += "--save-all"
  }

  Write-Host ""
  Write-Host "==== ML suggest ===="
  & $Python @suggestArgs
  if ($LASTEXITCODE -ne 0) {
    throw "ML suggest failed in round $round"
  }

  $candidateCsv = Get-LatestSuggestCsv -Dir $suggestDir
  $verifyArgs = @(
    "scripts\run_minute_opt_candidates.py",
    "--candidate-csv", $candidateCsv,
    "--output-dir", $verifyDir,
    "--limit", [string]$VerifyLimit,
    "--batch-size", [string]$VerifyBatchSize,
    "--early-stop-no-improve", [string]$VerifyEarlyStopNoImprove,
    "--baseline-score", [string]$baseline,
    "--workers", [string]$Workers,
    "--start-date", $StartDate,
    "--end-date", $EndDate,
    "--board", "all",
    "--min-trades", [string]$profile.ScoreMinTrades,
    "--target-trades", [string]$profile.ScoreTargetTrades,
    "--max-trades", [string]$profile.ScoreMaxTrades,
    "--top-n", "100",
    "--minute-parquet-root", $MinuteParquetRoot,
    "--minute-cache-max-symbol-days", [string]$MinuteCacheMaxSymbolDays
  )

  Write-Host ""
  Write-Host "==== True minute verify ===="
  Write-Host "CandidateCsv: $candidateCsv"
  & $Python @verifyArgs
  if ($LASTEXITCODE -ne 0) {
    throw "True minute verify failed in round $round"
  }

  Copy-VerifyFeedback -VerifyDir $verifyDir -FeedbackDir $FeedbackDir -Round $round
  $bestJsonPath = Join-Path $verifyDir ("round_{0:D2}_best_params.json" -f $round)
  $roundBest = Save-RoundBest -VerifyDir $verifyDir -Round $round -OutPath $bestJsonPath
  $after = Get-BestScore -RootPath $InputRoot
  $roundBestScore = ""
  if ($null -ne $roundBest) {
    $roundBestScore = $roundBest.score
  }
  $summaryRows += [pscustomobject]@{
    round = $round
    seed = $seed
    baseline_before = $baseline
    best_after = $after
    round_best_score = $roundBestScore
    profile_mode = $ProfileMode
    top_bases = $profile.TopBases
    global_ratio = $profile.GlobalRatio
    min_score = $profile.MinScore
    trees = $profile.Trees
    learning_rate = $profile.LearningRate
    num_leaves = $profile.NumLeaves
    suggest_dir = $suggestDir
    candidate_csv = $candidateCsv
    verify_dir = $verifyDir
    best_json = $bestJsonPath
  }
  $summaryRows | Export-Csv -LiteralPath $summaryPath -NoTypeInformation -Encoding UTF8
  Write-Host "Round $round done. Best before=$baseline after=$after"
  Write-Host "Round best params: $bestJsonPath"
}

Write-Host ""
Write-Host "All rounds done."
Write-Host "Summary: $summaryPath"
