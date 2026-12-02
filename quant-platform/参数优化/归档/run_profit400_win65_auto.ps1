param(
  [int]$Rounds = 20,
  [string]$InputRoot = (Join-Path $PSScriptRoot '..\..\result'),
  [string]$SuggestOutputRoot = (Join-Path $PSScriptRoot '..\..\result\ml_suggest_profit400_win65_auto'),
  [string]$VerifyOutputRoot = (Join-Path $PSScriptRoot '..\..\result\verify_profit400_win65_auto'),
  [int]$SeedStart = 20260801,
  [string]$StartDate = "2024-01-01",
  [string]$EndDate = "2026-05-13",
  [string]$MinuteParquetRoot = $(if ($env:QUANT_MINUTE_ROOT) { $env:QUANT_MINUTE_ROOT } else { Join-Path $PSScriptRoot '..\data\minute' }),
  [double]$TargetCumulative = 4.0,
  [double]$TargetWinRate = 0.65,
  [int]$TargetTradeCount = 60,
  [int]$ScoreMinTrades = 60,
  [int]$ScoreTargetTrades = 75,
  [int]$ScoreMaxTrades = 150,
  [int]$MaxCandidateCount = 1200000,
  [int]$MaxVerifyLimit = 700,
  [int]$MaxWorkers = 2,
  [double]$MinFreeGbToStart = 7.0,
  [ValidateSet("gpu", "cpu")]
  [string]$Device = "gpu"
)

$ErrorActionPreference = "Stop"
throw "Archived research launcher. Use research/search.py after G0, G0.5 and G1 pass."

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
  throw "Project venv python not found: $Python"
}

function Get-FreeMemoryGB {
  $os = Get-CimInstance Win32_OperatingSystem
  return [math]::Round($os.FreePhysicalMemory / 1MB, 2)
}

function Wait-ForMemory {
  param([double]$MinGb)
  $free = Get-FreeMemoryGB
  while ($free -lt $MinGb) {
    Write-Host ("[memory] free={0}GB, waiting for >= {1}GB" -f $free, $MinGb)
    Start-Sleep -Seconds 60
    $free = Get-FreeMemoryGB
  }
  return $free
}

function Get-MemoryProfile {
  param([double]$FreeGB)
  if ($FreeGB -lt 9.0) {
    return [pscustomobject]@{ CandidateCount = 250000; TopN = 600; VerifyLimit = 250; Workers = 1; BatchSize = 25; CacheDays = 400; Trees = 450; NumLeaves = 31 }
  }
  if ($FreeGB -lt 14.0) {
    return [pscustomobject]@{ CandidateCount = 450000; TopN = 900; VerifyLimit = 350; Workers = 1; BatchSize = 30; CacheDays = 600; Trees = 600; NumLeaves = 31 }
  }
  if ($FreeGB -lt 21.0) {
    return [pscustomobject]@{ CandidateCount = 800000; TopN = 1400; VerifyLimit = 500; Workers = 2; BatchSize = 40; CacheDays = 800; Trees = 700; NumLeaves = 31 }
  }
  return [pscustomobject]@{ CandidateCount = 1200000; TopN = 2000; VerifyLimit = 700; Workers = 2; BatchSize = 50; CacheDays = 900; Trees = 850; NumLeaves = 31 }
}

function Get-RoundPlan {
  param(
    [int]$Round,
    [double]$FreeGB
  )
  $mem = Get-MemoryProfile -FreeGB $FreeGB
  $phase = ($Round - 1) % 4
  if ($phase -eq 0) {
    $topBases = 260
    $globalRatio = 0.22
    $minScore = 100
    $localMode = "tight"
    $lr = 0.016
    $frequencyRelax = $false
  } elseif ($phase -eq 1) {
    $topBases = 180
    $globalRatio = 0.38
    $minScore = 0
    $localMode = "standard"
    $lr = 0.018
    $frequencyRelax = $false
  } elseif ($phase -eq 2) {
    $topBases = 320
    $globalRatio = 0.14
    $minScore = 50
    $localMode = "tight"
    $lr = 0.014
    $frequencyRelax = $true
  } else {
    $topBases = 160
    $globalRatio = 0.48
    $minScore = -200
    $localMode = "standard"
    $lr = 0.020
    $frequencyRelax = $false
  }
  return [pscustomobject]@{
    CandidateCount = [math]::Min($mem.CandidateCount, $MaxCandidateCount)
    TopN = [math]::Min($mem.TopN, [math]::Max(400, $MaxVerifyLimit * 3))
    VerifyLimit = [math]::Min($mem.VerifyLimit, $MaxVerifyLimit)
    Workers = [math]::Min($mem.Workers, $MaxWorkers)
    BatchSize = $mem.BatchSize
    CacheDays = $mem.CacheDays
    Trees = $mem.Trees
    NumLeaves = $mem.NumLeaves
    TopBases = $topBases
    GlobalRatio = $globalRatio
    MinScore = $minScore
    LocalMode = $localMode
    FrequencyRelax = $frequencyRelax
    LearningRate = $lr
  }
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

function Get-Double {
  param($Value, [double]$Default = 0.0)
  try {
    if ($null -eq $Value -or "$Value".Trim() -eq "") {
      return $Default
    }
    return [double]$Value
  } catch {
    return $Default
  }
}

function Get-BestObserved {
  param([string]$RootPath)
  $bestScore = $null
  $bestTarget = $null
  if (-not (Test-Path -LiteralPath $RootPath)) {
    return [pscustomobject]@{ BestScore = $bestScore; BestTarget = $bestTarget }
  }
  $files = Get-ChildItem -LiteralPath $RootPath -Recurse -Filter "*.csv" -File |
    Where-Object { $_.Name -like "ml_candidate_verify*.csv" -or $_.Name -like "divergence2_opt*.csv" -or $_.Name -like "minute_refine*.csv" }
  foreach ($file in $files) {
    try {
      Import-Csv -LiteralPath $file.FullName | ForEach-Object {
        $cum = Get-Double $_.all_cumulative_return
        $win = Get-Double $_.all_win_rate
        $trades = [int](Get-Double $_.all_trade_count)
        if ($trades -gt 0) {
          $objective = $cum * 120.0 + $win * 180.0 + [math]::Min($trades, $TargetTradeCount) * 1.5
          $item = [pscustomobject]@{
            File = $file.FullName
            Score = Get-Double $_.score -999.0
            Objective = $objective
            Cumulative = $cum
            WinRate = $win
            Trades = $trades
            Annual = Get-Double $_.all_annual_return
            Drawdown = Get-Double $_.all_max_drawdown
          }
          if ($null -eq $bestScore -or $item.Objective -gt $bestScore.Objective) {
            $bestScore = $item
          }
          if ($cum -ge $TargetCumulative -and $win -ge $TargetWinRate -and $trades -ge $TargetTradeCount) {
            if ($null -eq $bestTarget -or $cum -gt $bestTarget.Cumulative) {
              $bestTarget = $item
            }
          }
        }
      }
    } catch {
      Write-Host "Skip unreadable csv: $($file.FullName)"
    }
  }
  return [pscustomobject]@{ BestScore = $bestScore; BestTarget = $bestTarget }
}

Set-Location $Root
New-Item -ItemType Directory -Force -Path $SuggestOutputRoot | Out-Null
New-Item -ItemType Directory -Force -Path $VerifyOutputRoot | Out-Null

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$summaryPath = Join-Path $VerifyOutputRoot "profit400_win65_auto_summary_$stamp.csv"
$summaryRows = @()

Write-Host "Root: $Root"
Write-Host "InputRoot: $InputRoot"
Write-Host "SuggestOutputRoot: $SuggestOutputRoot"
Write-Host "VerifyOutputRoot: $VerifyOutputRoot"
Write-Host ("Target: cumulative>={0}, win_rate>={1}, trades>={2}" -f $TargetCumulative, $TargetWinRate, $TargetTradeCount)

for ($round = 1; $round -le $Rounds; $round++) {
  $freeBefore = Wait-ForMemory -MinGb $MinFreeGbToStart
  $plan = Get-RoundPlan -Round $round -FreeGB $freeBefore
  $seed = $SeedStart + $round - 1
  $roundName = "round_{0:D2}_seed_{1}" -f $round, $seed
  $suggestDir = Join-Path $SuggestOutputRoot $roundName
  $verifyDir = Join-Path $VerifyOutputRoot $roundName
  New-Item -ItemType Directory -Force -Path $suggestDir | Out-Null
  New-Item -ItemType Directory -Force -Path $verifyDir | Out-Null

  $observedBefore = Get-BestObserved -RootPath $InputRoot
  Write-Host ""
  Write-Host "================ Round $round / $Rounds ================"
  Write-Host ("[memory] free_before={0}GB" -f $freeBefore)
  if ($observedBefore.BestScore) {
    Write-Host ("[best] cum={0:N3} win={1:P2} trades={2} score={3:N3}" -f $observedBefore.BestScore.Cumulative, $observedBefore.BestScore.WinRate, $observedBefore.BestScore.Trades, $observedBefore.BestScore.Score)
  }
  Write-Host ("[plan] candidates={0} topN={1} verify={2} workers={3} batch={4} cache={5} topBases={6} global={7} minScore={8} trees={9} freqRelax={10}" -f $plan.CandidateCount, $plan.TopN, $plan.VerifyLimit, $plan.Workers, $plan.BatchSize, $plan.CacheDays, $plan.TopBases, $plan.GlobalRatio, $plan.MinScore, $plan.Trees, $plan.FrequencyRelax)

  $suggestArgs = @(
    "scripts\ml_suggest_divergence2_params.py",
    "--input-root", $InputRoot,
    "--output-dir", $suggestDir,
    "--candidate-count", [string]$plan.CandidateCount,
    "--top-n", [string]$plan.TopN,
    "--top-bases", [string]$plan.TopBases,
    "--global-ratio", [string]$plan.GlobalRatio,
    "--local-mode", $plan.LocalMode,
    "--model", "lightgbm",
    "--device", $Device,
    "--trees", [string]$plan.Trees,
    "--learning-rate", [string]$plan.LearningRate,
    "--num-leaves", [string]$plan.NumLeaves,
    "--min-score", [string]$plan.MinScore,
    "--score-mode", "profit400_win65",
    "--score-years", "2024,2025,2026",
    "--score-min-trades", [string]$ScoreMinTrades,
    "--score-target-trades", [string]$ScoreTargetTrades,
    "--score-max-trades", [string]$ScoreMaxTrades,
    "--diversify-top",
    "--seed", [string]$seed
  )
  if ($plan.FrequencyRelax) {
    $suggestArgs += "--frequency-relax"
  }

  Write-Host ""
  Write-Host "==== ML suggest ===="
  & $Python @suggestArgs
  if ($LASTEXITCODE -ne 0) {
    throw "ML suggest failed in round $round"
  }

  $candidateCsv = Get-LatestSuggestCsv -Dir $suggestDir
  $freeBeforeVerify = Wait-ForMemory -MinGb $MinFreeGbToStart
  $verifyArgs = @(
    "scripts\run_minute_opt_candidates.py",
    "--candidate-csv", $candidateCsv,
    "--output-dir", $verifyDir,
    "--limit", [string]$plan.VerifyLimit,
    "--batch-size", [string]$plan.BatchSize,
    "--early-stop-no-improve", [string]([math]::Max(180, [int]($plan.VerifyLimit * 0.7))),
    "--baseline-score", "-999",
    "--workers", [string]$plan.Workers,
    "--start-date", $StartDate,
    "--end-date", $EndDate,
    "--board", "all",
    "--min-trades", [string]$ScoreMinTrades,
    "--target-trades", [string]$ScoreTargetTrades,
    "--max-trades", [string]$ScoreMaxTrades,
    "--score-mode", "profit400_win65",
    "--top-n", "120",
    "--minute-parquet-root", $MinuteParquetRoot,
    "--minute-cache-max-symbol-days", [string]$plan.CacheDays
  )

  Write-Host ""
  Write-Host "==== True minute verify ===="
  Write-Host "CandidateCsv: $candidateCsv"
  Write-Host ("[memory] free_before_verify={0}GB" -f $freeBeforeVerify)
  & $Python @verifyArgs
  if ($LASTEXITCODE -ne 0) {
    throw "True minute verify failed in round $round"
  }

  $observedAfter = Get-BestObserved -RootPath $InputRoot
  $freeAfter = Get-FreeMemoryGB
  $hit = $false
  if ($observedAfter.BestTarget) {
    $hit = $true
    $targetPath = Join-Path $verifyDir "target_hit_profit400_win65.json"
    $observedAfter.BestTarget | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $targetPath -Encoding UTF8
    Write-Host ("[target-hit] cum={0:N3} win={1:P2} trades={2} file={3}" -f $observedAfter.BestTarget.Cumulative, $observedAfter.BestTarget.WinRate, $observedAfter.BestTarget.Trades, $observedAfter.BestTarget.File)
  }
  if ($observedAfter.BestScore) {
    Write-Host ("[after-best] cum={0:N3} win={1:P2} trades={2} score={3:N3}" -f $observedAfter.BestScore.Cumulative, $observedAfter.BestScore.WinRate, $observedAfter.BestScore.Trades, $observedAfter.BestScore.Score)
  }

  $summaryRows += [pscustomobject]@{
    round = $round
    seed = $seed
    free_before_gb = $freeBefore
    free_after_gb = $freeAfter
    candidate_count = $plan.CandidateCount
    top_n = $plan.TopN
    verify_limit = $plan.VerifyLimit
    workers = $plan.Workers
    batch_size = $plan.BatchSize
    cache_days = $plan.CacheDays
    top_bases = $plan.TopBases
    global_ratio = $plan.GlobalRatio
    min_score = $plan.MinScore
    frequency_relax = $plan.FrequencyRelax
    trees = $plan.Trees
    learning_rate = $plan.LearningRate
    candidate_csv = $candidateCsv
    verify_dir = $verifyDir
    best_cumulative = if ($observedAfter.BestScore) { $observedAfter.BestScore.Cumulative } else { "" }
    best_win_rate = if ($observedAfter.BestScore) { $observedAfter.BestScore.WinRate } else { "" }
    best_trades = if ($observedAfter.BestScore) { $observedAfter.BestScore.Trades } else { "" }
    target_hit = $hit
  }
  $summaryRows | Export-Csv -LiteralPath $summaryPath -NoTypeInformation -Encoding UTF8

  if ($hit) {
    Write-Host "Target reached. Stop."
    break
  }
}

Write-Host ""
Write-Host "Done."
Write-Host "Summary: $summaryPath"
