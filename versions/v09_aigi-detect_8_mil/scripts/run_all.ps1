# Chạy thực nghiệm trên Windows PowerShell (mục 10 tài liệu).
# Dùng:  .\scripts\run_all.ps1 -Stages 0,1
# Khuyến nghị: dùng WSL2 + scripts/run_all.sh. Script này chạy được trên Windows native cho các đợt chính.
param([int[]]$Stages = @(0,1,2,3,4,5))
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$PY = "python"
function Run { param([string[]]$a) Write-Host ">>> $a"; & $PY @a; if ($LASTEXITCODE -ne 0) { throw "Lỗi: $a" } }
$fams = (& $PY -c "from src.config import load_config;print(' '.join(load_config()['sim']['families']))").Split(" ")
$bench = (& $PY -c "from src.config import load_config;print(' '.join('test_'+k for k in load_config()['test_benchmarks']))").Split(" ")

foreach ($S in $Stages) {
  switch ($S) {
    0 { Write-Host "== Đợt 0: chuẩn bị dữ liệu =="
        Run @("-m","src.data","make-lists","--source","genimage")
        Run @("-m","src.data","make-lists","--source","benchmarks")
        Run @("-m","src.data","make-lists","--source","realpool")
        Run @("-m","src.data","build-debiased","--list","genimage_sd14_train")
        Run @("-m","src.data","build-debiased","--list","genimage_all_val")
        Run @("-m","src.features","cache-clip","--lists","genimage_sd14_train","genimage_sd14_train_debiased","genimage_all_val","genimage_all_val_debiased") }
    1 { Write-Host "== Đợt 1: E0-E3, V1, V2 =="
        Run @("-m","src.evaluate","bias-audit","--list","genimage_sd14_train")
        foreach ($F in "rgb","fft","hh","wpt","npr","clip") {
          Run @("-m","src.train","--exp","E1_${F}_raw","--features",$F,"--data","raw","--seeds","0","--set","train.test_lists=[genimage_all_val]")
          Run @("-m","src.train","--exp","E1_${F}_deb","--features",$F,"--data","debiased","--seeds","0","--set","train.test_lists=[genimage_all_val_debiased]") }
        Run @("-m","src.train_lr","--exp","E2_lr_all","--features","rgb,fft,hh,wpt,npr,clip","--n-train","20000")
        Run @("-m","src.train","--exp","V1_vit_npr","--trunk","vit","--features","npr","--seeds","0")
        Run @("-m","src.train","--exp","V2_vit_rgb","--trunk","vit_rgb","--pretrained","1","--seeds","0","--set","train.lr=1e-4")
        Run @("-m","src.train","--exp","S_resnet50","--trunk","resnet50","--pretrained","1","--seeds","0","--set","train.lr=1e-4")
        Run @("-m","src.train","--exp","S_convnext","--trunk","convnext","--pretrained","1","--seeds","0","--set","train.lr=1e-4")
        Run @("-m","src.train","--exp","S_dinov2_lp","--trunk","dinov2","--pretrained","1","--seeds","0","--set","train.freeze_backbone=true","train.lr=1e-3")
        Run @("-m","src.train","--exp","S_clip_lp","--trunk","clip_ft","--seeds","0","--set","train.clip_ft_blocks=0","train.lr=1e-3")
        Run @("-m","src.train","--exp","S_clip_ft","--trunk","clip_ft","--seeds","0","--set","train.clip_ft_blocks=2","train.lr=2e-5","train.batch_size=32") }
    2 { Write-Host "== Đợt 2: mô phỏng + N1 =="
        foreach ($f in $fams) {
          Run @("-m","src.simulate","--family",$f)
          Run @("-m","src.features","cache-clip","--lists","sim_$f")
          Run @("-m","src.train","--exp","N1_$f","--mode","a","--envs",$f,"--seeds","0") } }
    3 { Write-Host "== Đợt 3: N2-N4, V3 =="
        Run @("-m","src.train","--exp","N2_erm","--mode","a","--envs","all","--seeds","0","1","2")
        Run @("-m","src.train","--exp","N2_vrex","--mode","a","--envs","all","--beta","10","--lam","1e-3","--stage","select")
        Run @("-m","src.train","--exp","N2_final","--mode","a","--envs","all","--stage","final","--keep-from","N2_vrex","--seeds","0","1","2")
        Run @("-m","src.train","--exp","N4_b_vrex","--mode","b","--envs","all","--beta","10","--lam","1e-3","--stage","select")
        Run @("-m","src.train","--exp","N4_b_final","--mode","b","--envs","all","--stage","final","--keep-from","N4_b_vrex","--seeds","0","1","2")
        Run @("-m","src.train","--exp","V3_vit_vrex","--trunk","vit","--pretrained","1","--mode","b","--envs","all","--beta","10","--lam","1e-3","--stage","select","--set","train.lr=1e-4")
        Run @("-m","src.train","--exp","S_gated_convnext_vrex","--trunk","timm:convnext_tiny.fb_in22k","--pretrained","1","--mode","b","--envs","all","--beta","10","--lam","1e-3","--stage","select","--set","train.lr=1e-4")
        Run @("-m","src.train","--exp","S_gated_convnext_final","--trunk","timm:convnext_tiny.fb_in22k","--pretrained","1","--mode","b","--envs","all","--stage","final","--keep-from","S_gated_convnext_vrex","--seeds","0","1","2","--set","train.lr=1e-4")
        Run @("-m","src.plots","gates","--run","N4_b_vrex") }
    4 { Write-Host "== Đợt 4: ablation, dữ liệu, ProGAN, N5 =="
        foreach ($B in 1,100) { Run @("-m","src.train","--exp","E4_beta$B","--mode","b","--envs","all","--beta","$B","--lam","1e-3","--stage","select") }
        Run @("-m","src.train","--exp","E4_nogate","--mode","b","--envs","all","--beta","10","--lam","0","--stage","select")
        Run @("-m","src.train","--exp","E4_noaug","--mode","b","--envs","all","--stage","final","--keep-from","N4_b_vrex","--set","train.aug_prob=0")
        foreach ($N in 1000,5000,20000) { Run @("-m","src.train","--exp","E5_n$N","--mode","b","--envs","all","--stage","final","--keep-from","N4_b_vrex","--n-train","$N","--seeds","0","1","2") }
        Run @("-m","src.data","make-lists","--source","forensynths")
        Run @("-m","src.train","--exp","E6_progan","--protocol","progan4","--mode","b","--envs","all","--stage","final","--keep-from","N4_b_vrex","--seeds","0","1","2")
        Run @("-m","src.train","--exp","N5_k1","--mode","a","--envs","upsample","--seeds","0")
        Run @("-m","src.train","--exp","N5_k2","--mode","a","--envs","upsample,vae_sd","--seeds","0")
        Run @("-m","src.train","--exp","N5_k3","--mode","a","--envs","upsample,vae_sd,vae_sdxl","--seeds","0") }
    5 { Write-Host "== Đợt 5: đánh giá lớn =="
        $lists = @("genimage_all_val","genimage_all_val_debiased") + $bench
        Run (@("-m","src.evaluate","run","--runs","N2_final_s*","N4_b_final_s*","E1_*","V*","S_*","--lists") + $lists + @("--robust","all"))
        Run @("-m","src.evaluate","tables","--out","paper/tables")
        Run @("-m","src.plots","transfer","--runs","N1_*","--list","genimage_all_val") }
  }
}
Write-Host "Xong các đợt: $Stages"
