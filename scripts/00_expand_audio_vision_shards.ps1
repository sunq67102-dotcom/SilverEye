$ErrorActionPreference = "Continue"
$rawAudio = "D:\SilverEye-Workspace\01_raw\audio"
$rawVision = "D:\SilverEye-Workspace\01_raw\vision\openfaketiny"
New-Item -ItemType Directory -Force -Path "$rawAudio\cfad", "$rawAudio\inthewild", "$rawVision" | Out-Null

$tasks = @(
    # 声学：CFAD 多声码器 + 真实中文说话人 (8 个新分片) + InTheWild 续传 (1 片)
    @{ name = "cfad_test-00001"; min_mb = 250; url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD/resolve/main/data/test-00001-of-00014.parquet"; dst = "$rawAudio\cfad\test-00001-of-00014.parquet" },
    @{ name = "cfad_test-00002"; min_mb = 200; url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD/resolve/main/data/test-00002-of-00014.parquet"; dst = "$rawAudio\cfad\test-00002-of-00014.parquet" },
    @{ name = "cfad_test-00003"; min_mb = 200; url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD/resolve/main/data/test-00003-of-00014.parquet"; dst = "$rawAudio\cfad\test-00003-of-00014.parquet" },
    @{ name = "cfad_test-00005"; min_mb = 220; url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD/resolve/main/data/test-00005-of-00014.parquet"; dst = "$rawAudio\cfad\test-00005-of-00014.parquet" },
    @{ name = "cfad_test-00007"; min_mb = 220; url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD/resolve/main/data/test-00007-of-00014.parquet"; dst = "$rawAudio\cfad\test-00007-of-00014.parquet" },
    @{ name = "cfad_test-00009"; min_mb = 400; url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD/resolve/main/data/test-00009-of-00014.parquet"; dst = "$rawAudio\cfad\test-00009-of-00014.parquet" },
    @{ name = "cfad_test-00010"; min_mb = 290; url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD/resolve/main/data/test-00010-of-00014.parquet"; dst = "$rawAudio\cfad\test-00010-of-00014.parquet" },
    @{ name = "cfad_test-00013"; min_mb = 310; url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD/resolve/main/data/test-00013-of-00014.parquet"; dst = "$rawAudio\cfad\test-00013-of-00014.parquet" },
    @{ name = "itw_test-00000";  min_mb = 250; url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild/resolve/main/data/test-00000-of-00008.parquet"; dst = "$rawAudio\inthewild\test-00000-of-00008.parquet" },
    # 视觉：OpenFakeTiny 剩余全部 4 个分片（含 Reddit 真实社媒压缩集）
    @{ name = "oft_train-00001"; min_mb = 800; url = "https://huggingface.co/datasets/ComplexDataLab/OpenFakeTiny/resolve/main/core/train-00001-of-00002.parquet"; dst = "$rawVision\train-00001-of-00002.parquet" },
    @{ name = "oft_val-00000";   min_mb = 780; url = "https://huggingface.co/datasets/ComplexDataLab/OpenFakeTiny/resolve/main/core/validation-00000-of-00002.parquet"; dst = "$rawVision\validation-00000-of-00002.parquet" },
    @{ name = "oft_val-00001";   min_mb = 680; url = "https://huggingface.co/datasets/ComplexDataLab/OpenFakeTiny/resolve/main/core/validation-00001-of-00002.parquet"; dst = "$rawVision\validation-00001-of-00002.parquet" },
    @{ name = "oft_reddit-00000";min_mb = 730; url = "https://huggingface.co/datasets/ComplexDataLab/OpenFakeTiny/resolve/main/reddit/test-00000-of-00001.parquet"; dst = "$rawVision\reddit_test-00000-of-00001.parquet" }
)

Write-Host "[EXPAND] Starting 3-way parallel download of $($tasks.Count) shards (~5.5 GB total)..."
$tasks | ForEach-Object -ThrottleLimit 3 -Parallel {
    $t = $_
    $dst = $t.dst
    $name = $t.name
    $minBytes = [int64]$t.min_mb * 1024 * 1024
    if ((Test-Path $dst) -and ((Get-Item $dst).Length -ge $minBytes)) {
        $mb = [math]::Round((Get-Item $dst).Length / 1MB, 1)
        Write-Host "  [SKIP-OK] $name already ready ($mb MB)"
        return
    }
    $ok = $false
    for ($try = 1; $try -le 6; $try++) {
        & curl.exe -f -L -C - --ssl-no-revoke --retry 2 --retry-delay 2 --connect-timeout 20 --speed-limit 20000 --speed-time 25 -sS -o "$dst" "$($t.url)"
        $code = $LASTEXITCODE
        $sz = if (Test-Path $dst) { (Get-Item $dst).Length } else { 0 }
        $mb = [math]::Round($sz / 1MB, 1)
        if ($code -eq 0 -and $sz -ge $minBytes) {
            Write-Host "  [OK] $name ($mb MB)"
            $ok = $true
            break
        }
        Write-Host "  [RETRY $try/6] $name code=$code cur=${mb}MB"
        Start-Sleep -Seconds 3
    }
    if (-not $ok) {
        Write-Host "  [FAIL] $name did not reach expected size!"
    }
}

Write-Host "`n=== Download Summary ==="
$allOk = $true
foreach ($t in $tasks) {
    $sz = if (Test-Path $t.dst) { (Get-Item $t.dst).Length } else { 0 }
    $mb = [math]::Round($sz / 1MB, 1)
    $st = if ($sz -ge ([int64]$t.min_mb * 1024 * 1024)) { "OK" } else { "INCOMPLETE"; $allOk = $false }
    Write-Host ("  [{0,-10}] {1,-18} {2,7} MB" -f $st, $t.name, $mb)
}
if (-not $allOk) { exit 2 }
Write-Host "[EXPAND DOWNLOAD ALL OK]"
