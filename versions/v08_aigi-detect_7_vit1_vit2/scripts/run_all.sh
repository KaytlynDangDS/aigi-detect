#!/usr/bin/env bash
# Chạy toàn bộ thực nghiệm theo 5 đợt (mục 10 tài liệu). Linux / WSL2 / macOS.
# Dùng:  bash scripts/run_all.sh 1        # chỉ đợt 1
#        bash scripts/run_all.sh 0 1 2 3  # nhiều đợt
# Chạy lại an toàn: run nào đã có result.json sẽ được bỏ qua.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
STAGES=${@:-0 1 2 3 4 5}
FAMS=$($PY -c "from src.config import load_config;print(','.join(load_config()['sim']['families']))")
BENCH=$($PY -c "from src.config import load_config;print(' '.join('test_'+k for k in load_config()['test_benchmarks']))")

for S in $STAGES; do
case $S in
0)  echo "== Đợt 0: chuẩn bị dữ liệu =="
    $PY -m src.data make-lists --source genimage
    $PY -m src.data make-lists --source forensynths || true
    $PY -m src.data make-lists --source benchmarks
    $PY -m src.data make-lists --source realpool
    $PY -m src.data stats --list genimage_sd14_train
    $PY -m src.data build-debiased --list genimage_sd14_train
    $PY -m src.data build-debiased --list genimage_all_val
    $PY -m src.features cache-clip --lists genimage_sd14_train genimage_sd14_train_debiased genimage_all_val genimage_all_val_debiased
    ;;
1)  echo "== Đợt 1: E0-E3, V1, V2 =="
    $PY -m src.evaluate bias-audit --list genimage_sd14_train
    for F in rgb fft hh wpt npr clip; do
      $PY -m src.train --exp E1_${F}_raw --features $F --data raw --seeds 0 \
          --set train.test_lists=[genimage_all_val]
      $PY -m src.train --exp E1_${F}_deb --features $F --data debiased --seeds 0 \
          --set train.test_lists=[genimage_all_val_debiased]
    done
    $PY -m src.evaluate bias-audit --list genimage_all_val --run E1_npr_raw_s0
    for F in fft hh wpt npr clip rgb,fft,hh,wpt,npr,clip; do
      $PY -m src.train_lr --exp E2_lr_${F//,/-} --features $F --n-train 20000
    done
    $PY -m src.train --exp V1_vit_npr --trunk vit --features npr --seeds 0
    $PY -m src.train --exp V1_vit_hh  --trunk vit --features hh  --seeds 0
    $PY -m src.train --exp V2_vit_rgb --trunk vit_rgb --pretrained 1 --seeds 0 --set train.lr=1e-4
    # Mô hình mạnh từ khảo sát (mục 8.6), train ERM trên cùng dữ liệu
    $PY -m src.train --exp S_resnet50  --trunk resnet50 --pretrained 1 --seeds 0 --set train.lr=1e-4
    $PY -m src.train --exp S_convnext  --trunk convnext --pretrained 1 --seeds 0 --set train.lr=1e-4
    $PY -m src.train --exp S_dinov2_lp --trunk dinov2 --pretrained 1 --seeds 0 --set train.freeze_backbone=true train.lr=1e-3
    $PY -m src.train --exp S_clip_lp   --trunk clip_ft --seeds 0 --set train.clip_ft_blocks=0 train.lr=1e-3
    $PY -m src.train --exp S_clip_ft   --trunk clip_ft --seeds 0 --set train.clip_ft_blocks=2 train.lr=2e-5 train.batch_size=32
    ;;
2)  echo "== Đợt 2: mô phỏng + N1 =="
    IFS=',' read -ra FA <<< "$FAMS"
    for S2 in "${FA[@]}"; do
      $PY -m src.simulate --family $S2
      $PY -m src.features cache-clip --lists sim_$S2
      $PY -m src.train --exp N1_$S2 --mode a --envs $S2 --seeds 0
    done
    ;;
3)  echo "== Đợt 3: N2, N3, N4, V3 =="
    $PY -m src.train --exp N2_erm      --mode a --envs all --seeds 0 1 2
    $PY -m src.train --exp N2_vrex     --mode a --envs all --beta 10 --lam 1e-3 --stage select
    $PY -m src.train --exp N2_final    --mode a --envs all --stage final --keep-from N2_vrex --seeds 0 1 2
    $PY -m src.train --exp N4_b_vrex   --mode b --envs all --beta 10 --lam 1e-3 --stage select
    $PY -m src.train --exp N4_b_final  --mode b --envs all --stage final --keep-from N4_b_vrex --seeds 0 1 2
    $PY -m src.train --exp V3_vit_vrex  --trunk vit --pretrained 1 --mode b --envs all --beta 10 --lam 1e-3 --stage select --set train.lr=1e-4
    $PY -m src.train --exp V3_vit_final --trunk vit --pretrained 1 --mode b --envs all --stage final --keep-from V3_vit_vrex --seeds 0 --set train.lr=1e-4
    # Phương pháp chính trên thân mạnh nhất của đợt 1 (đổi tên thân nếu kết quả khác)
    $PY -m src.train --exp S_gated_convnext_vrex  --trunk timm:convnext_tiny.fb_in22k --pretrained 1 --mode b --envs all --beta 10 --lam 1e-3 --stage select --set train.lr=1e-4
    $PY -m src.train --exp S_gated_convnext_final --trunk timm:convnext_tiny.fb_in22k --pretrained 1 --mode b --envs all --stage final --keep-from S_gated_convnext_vrex --seeds 0 1 2 --set train.lr=1e-4
    $PY -m src.plots gates --run N2_vrex
    $PY -m src.plots gates --run N4_b_vrex
    ;;
4)  echo "== Đợt 4: ablation, dữ liệu, ProGAN, N5 =="
    for B in 1 100; do $PY -m src.train --exp E4_beta$B --mode b --envs all --beta $B --lam 1e-3 --stage select; done
    $PY -m src.train --exp E4_nogate --mode b --envs all --beta 10 --lam 0 --stage select
    $PY -m src.train --exp E4_noaug  --mode b --envs all --stage final --keep-from N4_b_vrex --set train.aug_prob=0
    for N in 1000 5000 20000; do
      $PY -m src.train --exp E5_n${N} --mode b --envs all --stage final --keep-from N4_b_vrex --n-train $N --seeds 0 1 2
    done
    $PY -m src.data make-lists --source forensynths
    $PY -m src.train --exp E6_progan --protocol progan4 --mode b --envs all --stage final --keep-from N4_b_vrex --seeds 0 1 2
    $PY -m src.train --exp N5_k1 --mode a --envs upsample --seeds 0
    $PY -m src.train --exp N5_k2 --mode a --envs upsample,vae_sd --seeds 0
    $PY -m src.train --exp N5_k3 --mode a --envs upsample,vae_sd,vae_sdxl --seeds 0
    ;;
5)  echo "== Đợt 5: đánh giá lớn, độ bền, bảng, hình =="
    $PY -m src.evaluate run --runs "N2_final_s*" "N4_b_final_s*" "E1_*" "V*" "E6_*" "S_*" \
        --lists genimage_all_val genimage_all_val_debiased $BENCH --robust all
    $PY -m src.evaluate profile --run N4_b_final_s0
    $PY -m src.evaluate tables --out paper/tables
    $PY -m src.plots transfer --runs "N1_*" --list genimage_all_val
    $PY -m src.plots robust --runs N4_b_final_s0 S_gated_convnext_final_s0 E1_npr_raw_s0 E1_hh_raw_s0 S_clip_ft_s0 S_convnext_s0 --list genimage_all_val
    ;;
esac
done
echo "Xong các đợt: $STAGES"
