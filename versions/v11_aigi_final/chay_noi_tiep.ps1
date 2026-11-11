# Chờ train_mil (eval 10 run) xong -> train + test ViT thuần -> gom kết quả -> đóng gói demo zip.
# Mỗi bước ghi log riêng; bước nào lỗi vẫn chạy bước sau (gom kết quả với những gì đã có).
$ErrorActionPreference = 'Continue'
$P   = 'C:\Users\OS_MAY_002\Downloads\aigi-detect_2\aigi-detect_7\aigi-detect'
$PY  = Join-Path $P '.venv\Scripts\python.exe'
$LOG = Join-Path $P 'chay_noi_tiep.log'
Set-Location $P
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$env:HF_HOME = 'C:/Users/OS_MAY_002/Downloads/aigi-detect_2/aigi-data/hf_cache'
function Say($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File $LOG -Append -Encoding utf8 }
function RunPy($script, $outLog) {
    Say "BAT DAU $script"
    & $PY -u $script *>> (Join-Path $P $outLog)
    $c = $LASTEXITCODE
    "exit=$c" | Out-File (Join-Path $P $outLog) -Append -Encoding utf8
    Say "XONG $script exit=$c"
    return $c
}
Say 'Cho train_mil.py (eval 10 run) ket thuc...'
while ($true) {
    $alive = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*train_mil.py*' }
    $done  = Select-String -Path (Join-Path $P 'train_mil_full.log') -Pattern 'Bảng tổng hợp' -Encoding UTF8 -Quiet
    if ($done -or -not $alive) { break }
    Start-Sleep -Seconds 60
}
Say "train_mil ket thuc (thay 'Bang tong hop': $done)"
Start-Sleep -Seconds 20
RunPy 'train_vit_thuan.py'         'train_vit_thuan.log'   | Out-Null
RunPy 'tong_hop_ket_qua_full.py'   'tong_hop_ket_qua.log'  | Out-Null
RunPy 'tao_goi_demo.py'            'tao_goi_demo.log'      | Out-Null
Say 'HOAN TAT CHUOI'
