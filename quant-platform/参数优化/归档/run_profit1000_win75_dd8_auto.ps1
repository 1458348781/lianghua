param(
  [int]$Rounds = 30,
  [string]$InputRoot = (Join-Path $PSScriptRoot '..\..\result'),
  [string]$SuggestOutputRoot = (Join-Path $PSScriptRoot '..\..\result\profit1000_win75_dd8\auto_ml_suggest'),
  [string]$VerifyOutputRoot = (Join-Path $PSScriptRoot '..\..\result\profit1000_win75_dd8\auto_verify'),
  [int]$SeedStart = 20260901,
  [string]$StartDate = "2024-01-01",
  [string]$EndDate = "2026-05-11",
  [string]$MinuteParquetRoot = $(if ($env:QUANT_MINUTE_ROOT) { $env:QUANT_MINUTE_ROOT } else { Join-Path $PSScriptRoot '..\data\minute' }),
  [double]$TargetCumulative = 10.0,
  [double]$TargetWinRate = 0.75,
  [int]$TargetTradeCount = 90,
  [double]$MaxDrawdownAbs = 0.08,
  [int]$ScoreMinTrades = 90,
  [int]$ScoreTargetTrades = 110,
  [int]$ScoreMaxTrades = 180,
  [int]$MaxCandidateCount = 1000000,
  [int]$MaxVerifyLimit = 650,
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
    return [pscustomobject]@{ CandidateCount = 250000; TopN = 700; VerifyLimit = 220; Workers = 1; BatchSize = 25; CacheDays = 350; Trees = 550; NumLeaves = 31 }
  }
  if ($FreeGB -lt 14.0) {
    return [pscustomobject]@{ CandidateCount = 400000; TopN = 1100; VerifyLimit = 320; Workers = 1; BatchSize = 30; CacheDays = 500; Trees = 700; NumLeaves = 31 }
  }
  if ($FreeGB -lt 21.0) {
    return [pscustomobject]@{ CandidateCount = 700000; TopN = 1800; VerifyLimit = 480; Workers = 2; BatchSize = 40; CacheDays = 700; Trees = 900; NumLeaves = 63 }
  }
  return [pscustomobject]@{ CandidateCount = 1000000; TopN = 2600; VerifyLimit = 650; Workers = 2; BatchSize = 50; CacheDays = 900; Trees = 1150; NumLeaves = 63 }
}

function Get-RoundPlan {
  param(
    [int]$Round,
    [double]$FreeGB
  )
  $mem = Get-MemoryProfile -FreeGB $FreeGB
  $phase = ($Round - 1) % 5

  if ($phase -eq 0) {
    $topBases = 650
    $globalRatio = 0.12
    $minScore = -500
    $localMode = "tight"
    $lr = 0.012
    $frequencyRelax = $false
    $leaves = $mem.NumLeaves
  } elseif ($phase -eq 1) {
    $topBases = 450
    $globalRatio = 0.28
    $minScore = -2000
    $localMode = "standard"
    $lr = 0.014
    $frequencyRelax = $true
    $leaves = 31
  } elseif ($phase -eq 2) {
    $topBases = 900
    $globalRatio = 0.08
    $minScore = -800
    $localMode = "tight"
    $lr = 0.011
    $frequencyRelax = $true
    $leaves = $mem.NumLeaves
  } elseif ($phase -eq 3) {
    $topBases = 320
    $globalRatio = 0.45
    $minScore = -3000
    $localMode = "standard"
    $lr = 0.016
    $frequencyRelax = $false
    $leaves = 31
  } else {
    $topBases = 1200
    $globalRatio = 0.05
    $minScore = -300
    $localMode = "tight"
    $lr = 0.010
    $frequencyRelax = $true
    $leaves = $mem.NumLeaves
  }

  return [pscustomobject]@{
    CandidateCount = [math]::Min($mem.CandidateCount, $MaxCandidateCount)
    TopN = [math]::Min($mem.TopN, [math]::Max(700, $MaxVerifyLimit * 4))
    VerifyLimit = [math]::Min($mem.VerifyLimit, $MaxVerifyLimit)
    Workers = [math]::Min($mem.Workers, $MaxWorkers)
    BatchSize = $mem.BatchSize
    CacheDays = $mem.CacheDays
    Trees = $mem.Trees
    NumLeaves = $leaves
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
  param([string[]]$RootPaths)
  $bestObjective = $null
  $bestTarget = $null
  $seenFiles = @{}

  foreach ($rootPath in $RootPaths) {
    if (-not (Test-Path -LiteralPath $rootPath)) {
      continue
    }
    $files = Get-ChildItem -LiteralPath $rootPath -Recurse -Filter "*.csv" -File |
      Where-Object { $_.Name -like "ml_candidate_verify*.csv" -or $_.Name -like "divergence2_opt*.csv" -or $_.Name -like "minute_refine*.csv" }

    foreach ($file in $files) {
      if ($seenFiles.ContainsKey($file.FullName)) {
        continue
      }
      $seenFiles[$file.FullName] = $true
      try {
        Import-Csv -LiteralPath $file.FullName | ForEach-Object {
          $cum = Get-Double $_.all_cumulative_return
          $win = Get-Double $_.all_win_rate
          $trades = [int](Get-Double $_.all_trade_count)
          $dd = Get-Double $_.all_max_drawdown
          if ($trades -gt 0) {
            $cumGap = [math]::Max(0.0, $TargetCumulative - $cum)
            $winGap = [math]::Max(0.0, $TargetWinRate - $win)
            $tradeGap = [math]::Max(0.0, $TargetTradeCount - $trades)
            $ddGap = [math]::Max(0.0, [math]::Abs($dd) - $MaxDrawdownAbs)
            $objective = $cum * 120.0 + $win * 260.0 + [math]::Min($trades, 140) * 1.8 - $cumGap * 280.0 - $winGap * 1300.0 - $tradeGap * 25.0 - $ddGap * 2500.0
            $item = [pscustomobject]@{
              File = $file.FullName
              Score = Get-Double $_.score -999.0
              Objective = $objective
              Cumulative = $cum
              WinRate = $win
              Trades = $trades
              Annual = Get-Double $_.all_annual_return
              Drawdown = $dd
              Sharpe = Get-Double $_.all_sharpe
            }
            if ($null -eq $bestObjective -or $item.Objective -gt $bestObjective.Objective) {
              $bestObjective = $item
            }
            if ($cum -ge $TargetCumulative -and $win -ge $TargetWinRate -and $trades -ge $TargetTradeCount -and [math]::Abs($dd) -le $MaxDrawdownAbs) {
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
  }
  return [pscustomobject]@{ BestObjective = $bestObjective; BestTarget = $bestTarget }
}

Set-Location $Root
New-Item -ItemType Directory -Force -Path $SuggestOutputRoot | Out-Null
New-Item -ItemType Directory -Force -Path $VerifyOutputRoot | Out-Null

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$summaryPath = Join-Path $VerifyOutputRoot "profit1000_win75_dd8_auto_summary_$stamp.csv"
$summaryRows = @()

Write-Host "Root: $Root"
Write-Host "InputRoot: $InputRoot"
Write-Host "SuggestOutputRoot: $SuggestOutputRoot"
Write-Host "VerifyOutputRoot: $VerifyOutputRoot"
Write-Host ("Target: cumulative>={0}, win_rate>={1}, trades>={2}, max_drawdown_abs<={3}" -f $TargetCumulative, $TargetWinRate, $TargetTradeCount, $MaxDrawdownAbs)

for ($round = 1; $round -le $Rounds; $round++) {
  $freeBefore = Wait-ForMemory -MinGb $MinFreeGbToStart
  $plan = Get-RoundPlan -Round $round -FreeGB $freeBefore
  $seed = $SeedStart + $round - 1
  $roundName = "round_{0:D2}_seed_{1}" -f $round, $seed
  $suggestDir = Join-Path $SuggestOutputRoot $roundName
  $verifyDir = Join-Path $VerifyOutputRoot $roundName
  New-Item -ItemType Directory -Force -Path $suggestDir | Out-Null
  New-Item -ItemType Directory -Force -Path $verifyDir | Out-Null

  $observedBefore = Get-BestObserved -RootPaths @($InputRoot, $VerifyOutputRoot)
  Write-Host ""
  Write-Host "================ Round $round / $Rounds ================"
  Write-Host ("[memory] free_before={0}GB" -f $freeBefore)
  if ($observedBefore.BestObjective) {
    Write-Host ("[best] cum={0:P2} win={1:P2} trades={2} dd={3:P2} score={4:N3} file={5}" -f $observedBefore.BestObjective.Cumulative, $observedBefore.BestObjective.WinRate, $observedBefore.BestObjective.Trades, $observedBefore.BestObjective.Drawdown, $observedBefore.BestObjective.Score, $observedBefore.BestObjective.File)
  }
  Write-Host ("[plan] candidates={0} topN={1} verify={2} workers={3} batch={4} cache={5} topBases={6} global={7} minScore={8} trees={9} leaves={10} freqRelax={11}" -f $plan.CandidateCount, $plan.TopN, $plan.VerifyLimit, $plan.Workers, $plan.BatchSize, $plan.CacheDays, $plan.TopBases, $plan.GlobalRatio, $plan.MinScore, $plan.Trees, $plan.NumLeaves, $plan.FrequencyRelax)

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
    "--score-mode", "profit1000_win75_dd8",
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
    "--early-stop-no-improve", [string]([math]::Max(220, [int]($plan.VerifyLimit * 0.85))),
    "--baseline-score", "-999",
    "--workers", [string]$plan.Workers,
    "--start-date", $StartDate,
    "--end-date", $EndDate,
    "--board", "all",
    "--min-trades", [string]$ScoreMinTrades,
    "--target-trades", [string]$ScoreTargetTrades,
    "--max-trades", [string]$ScoreMaxTrades,
    "--score-mode", "profit1000_win75_dd8",
    "--top-n", "150",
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

  $observedAfter = Get-BestObserved -RootPaths @($InputRoot, $VerifyOutputRoot)
  $freeAfter = Get-FreeMemoryGB
  $hit = $false
  if ($observedAfter.BestTarget) {
    $hit = $true
    $targetPath = Join-Path $verifyDir "target_hit_profit1000_win75_dd8.json"
    $observedAfter.BestTarget | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $targetPath -Encoding UTF8
    Write-Host ("[target-hit] cum={0:P2} win={1:P2} trades={2} dd={3:P2} file={4}" -f $observedAfter.BestTarget.Cumulative, $observedAfter.BestTarget.WinRate, $observedAfter.BestTarget.Trades, $observedAfter.BestTarget.Drawdown, $observedAfter.BestTarget.File)
  }
  if ($observedAfter.BestObjective) {
    Write-Host ("[after-best] cum={0:P2} win={1:P2} trades={2} dd={3:P2} score={4:N3} file={5}" -f $observedAfter.BestObjective.Cumulative, $observedAfter.BestObjective.WinRate, $observedAfter.BestObjective.Trades, $observedAfter.BestObjective.Drawdown, $observedAfter.BestObjective.Score, $observedAfter.BestObjective.File)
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
    num_leaves = $plan.NumLeaves
    candidate_csv = $candidateCsv
    verify_dir = $verifyDir
    best_cumulative = if ($observedAfter.BestObjective) { $observedAfter.BestObjective.Cumulative } else { "" }
    best_win_rate = if ($observedAfter.BestObjective) { $observedAfter.BestObjective.WinRate } else { "" }
    best_trades = if ($observedAfter.BestObjective) { $observedAfter.BestObjective.Trades } else { "" }
    best_drawdown = if ($observedAfter.BestObjective) { $observedAfter.BestObjective.Drawdown } else { "" }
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
