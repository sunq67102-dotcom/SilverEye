$ErrorActionPreference = "Continue"
$rawAudio = "D:\SilverEye-Workspace\01_raw\audio"
New-Item -ItemType Directory -Force -Path "$rawAudio\cfad","$rawAudio\aishell1","$rawAudio\inthewild" | Out-Null

$downloads = @(
    @{ url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD/resolve/main/data/test-00012-of-00014.parquet"; dst = "$rawAudio\cfad\test-00012-of-00014.parquet" },
    @{ url = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild/resolve/main/data/test-00000-of-00008.parquet"; dst = "$rawAudio\inthewild\test-00000-of-00008.parquet" },
    @{ url = "https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/main/data_aishell/wav/S0002.tar.gz"; dst = "$rawAudio\aishell1\S0002.tar.gz" },
    @{ url = "https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/main/data_aishell/wav/S0003.tar.gz"; dst = "$rawAudio\aishell1\S0003.tar.gz" },
    @{ url = "https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/main/data_aishell/wav/S0004.tar.gz"; dst = "$rawAudio\aishell1\S0004.tar.gz" },
    @{ url = "https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/main/data_aishell/wav/S0005.tar.gz"; dst = "$rawAudio\aishell1\S0005.tar.gz" },
    @{ url = "https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/main/data_aishell/wav/S0006.tar.gz"; dst = "$rawAudio\aishell1\S0006.tar.gz" },
    @{ url = "https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/main/data_aishell/wav/S0007.tar.gz"; dst = "$rawAudio\aishell1\S0007.tar.gz" },
    @{ url = "https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/main/data_aishell/wav/S0008.tar.gz"; dst = "$rawAudio\aishell1\S0008.tar.gz" },
    @{ url = "https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/main/data_aishell/wav/S0009.tar.gz"; dst = "$rawAudio\aishell1\S0009.tar.gz" }
)

$i = 0
foreach ($item in $downloads) {
    $i++
    $dst = $item.dst
    $name = Split-Path $dst -Leaf
    Write-Host "[$i/$($downloads.Count)] Downloading $name ..."
    $ok = $false
    for ($try = 1; $try -le 4; $try++) {
        & curl.exe -f -L -C - --retry 2 --connect-timeout 15 --speed-limit 15000 --speed-time 20 -sS -o "$dst" "$($item.url)"
        if ($LASTEXITCODE -eq 0 -and (Test-Path $dst) -and (Get-Item $dst).Length -gt 1000000) {
            $mb = [math]::Round((Get-Item $dst).Length / 1MB, 1)
            Write-Host "  [OK] $name ($mb MB)"
            $ok = $true
            break
        }
        Write-Host "  [RETRY $try/4] $name exit=$LASTEXITCODE"
        Start-Sleep -Seconds 2
    }
    if (-not $ok) { Write-Host "  [WARN] Failed $name after retries" }
}
Write-Host "[CURL AUDIO DONE]"
