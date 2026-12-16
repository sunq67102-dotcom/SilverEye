$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$dir=Join-Path $pwd '01_raw_v3/sapi_heldout'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$v=New-Object -ComObject SAPI.SpVoice
$voices=$v.GetVoices('Language=804')
if ($voices.Count -lt 1) {throw 'Missing zh-CN voice'}
$v.Voice=$voices.Item(0)
$seen=@{}
$count=0
foreach($line in [IO.File]::ReadLines("$pwd\01_raw_v3\AISHELL-1\aishell_transcript_v0.8.txt")){
 if($line -notmatch '^(BAC009S09\d\dW\d+)\s+(.+)$'){continue}
 $id=$Matches[1]
 $words=$Matches[2] -replace '\s',''
 if($words.Length -lt 12 -or $words.Length -gt 30 -or $seen.ContainsKey($words)){continue}
 $seen[$words]=$true
 $file=Join-Path $dir "$id.wav"
 if(!(Test-Path -LiteralPath $file)){
    $stream=New-Object -ComObject SAPI.SpFileStream
    $stream.Format.Type=18
    $stream.Open("$file.partial",3,$false)
    $v.AudioOutputStream=$stream
    $v.Rate=($count%5)-2
    try{[void]$v.Speak($words,16)}finally{$stream.Close()}
    if((Get-Item "$file.partial").Length -lt 12000){throw 'Invalid speech'}
    Move-Item -LiteralPath "$file.partial" -Destination $file
 }
 $count++
 if($count -ge 625){break}
}
$count
