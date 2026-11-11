# KẾT QUẢ TEST — chế độ TOÀN ẢNH (không cắt) + ViT thuần

Tạo lúc 2026-11-10 13:38. Thư mục run: `C:\Users\OS_MAY_002\Downloads\aigi-detect_2\aigi-data\runs`. Mỗi bộ test: 600 ảnh thật + 600 ảnh AI cho mỗi bộ sinh (8 bộ sinh). Điểm = chấm cả ảnh (cửa sổ trượt + attention với run _full; mọi mảnh gộp trung bình logit với ViT thuần). Cột 'cũ' = run cắt vùng giữa 256x256 trước đây (eval_clean.json) để so sánh.


## Bộ test gốc (`genimage_all_val_s600`)

| Run | Mô tả | AUROC TB | AUROC cũ | AP TB | Acc (ngưỡng VAL) | AUROC seen | AUROC unseen | sd14 | sd15 | mj | wukong | adm | glide | vqdm | biggan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VIT1_rgb_deb_full_s0 | GĐ1 ViT chỉ RGB (dữ liệu sạch) | 0.752 | 0.806 | 0.757 | 0.669 | 0.927 | 0.576 | 0.972 | 0.980 | 0.855 | 0.902 | 0.543 | 0.750 | 0.496 | 0.515 |
| VIT2_wpt_deb_full_s0 | GĐ2 ViT trên wavelet 16 dải | 0.783 | 0.823 | 0.786 | 0.692 | 0.935 | 0.632 | 0.989 | 0.987 | 0.833 | 0.930 | 0.400 | 0.779 | 0.587 | 0.760 |
| VIT2_hh_deb_full_s0 | GĐ2 ViT trên HH | 0.747 | 0.717 | 0.702 | 0.692 | 0.714 | 0.781 | 0.734 | 0.753 | 0.870 | 0.499 | 0.711 | 0.884 | 0.685 | 0.843 |
| VIT2_npr_deb_full_s0 | GĐ2 ViT trên NPR | 0.722 | 0.758 | 0.715 | 0.629 | 0.870 | 0.575 | 0.928 | 0.937 | 0.907 | 0.707 | 0.305 | 0.889 | 0.542 | 0.563 |
| VIT2_fft_deb_full_s0 | GĐ2 chỉ Fourier (không thân ViT) | 0.782 | 0.773 | 0.777 | 0.708 | 0.746 | 0.818 | 0.800 | 0.822 | 0.676 | 0.685 | 0.806 | 0.954 | 0.680 | 0.830 |
| VIT2_clip_deb_full_s0 | GĐ2 chỉ CLIP (không thân ViT) | 0.884 | 0.910 | 0.873 | 0.755 | 0.955 | 0.813 | 0.982 | 0.985 | 0.908 | 0.945 | 0.728 | 0.913 | 0.773 | 0.839 |
| VIT3_all_erm_full_s0 | GĐ3 ViT + tất cả đặc trưng, ERM | 0.799 | 0.815 | 0.780 | 0.686 | 0.958 | 0.641 | 0.985 | 0.983 | 0.932 | 0.930 | 0.581 | 0.844 | 0.558 | 0.582 |
| VIT1_rgb_raw_full_s0 | GĐ1 ViT chỉ RGB (dữ liệu gốc) | 0.780 | 0.780 | 0.784 | 0.687 | 0.971 | 0.590 | 0.999 | 0.999 | 0.892 | 0.992 | 0.430 | 0.722 | 0.591 | 0.616 |
| VIT3_all_vrex_select_full | GĐ3 chọn cổng + V-REx | 0.935 | – | 0.933 | 0.857 | 0.919 | 0.950 | 0.948 | 0.958 | 0.889 | 0.880 | 0.921 | 0.984 | 0.915 | 0.980 |
| VIT3_all_vrex_final_full_s0 | GĐ3 ViT + tất cả + V-REx (mô hình chính) | 0.952 | 0.932 | 0.951 | 0.878 | 0.942 | 0.962 | 0.978 | 0.984 | 0.884 | 0.923 | 0.952 | 0.984 | 0.927 | 0.986 |
| VIT0_vit_thuan_s0 | ViT thuần (ViT-S/16 pretrained, chỉ ảnh RGB, không đặc trưng/CLIP/cổng/MIL) | 0.845 | – | 0.829 | 0.694 | 0.973 | 0.717 | 0.993 | 0.995 | 0.947 | 0.955 | 0.608 | 0.813 | 0.683 | 0.763 |

## Bộ test sạch (`genimage_all_val_debiased_s600`)

| Run | Mô tả | AUROC TB | AUROC cũ | AP TB | Acc (ngưỡng VAL) | AUROC seen | AUROC unseen | sd14 | sd15 | mj | wukong | adm | glide | vqdm | biggan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VIT1_rgb_deb_full_s0 | GĐ1 ViT chỉ RGB (dữ liệu sạch) | 0.859 | 0.891 | 0.845 | 0.721 | 0.957 | 0.761 | 0.986 | 0.992 | 0.878 | 0.971 | 0.728 | 0.853 | 0.702 | 0.762 |
| VIT2_wpt_deb_full_s0 | GĐ2 ViT trên wavelet 16 dải | 0.838 | 0.872 | 0.833 | 0.729 | 0.953 | 0.724 | 0.995 | 0.994 | 0.847 | 0.976 | 0.522 | 0.826 | 0.700 | 0.848 |
| VIT2_hh_deb_full_s0 | GĐ2 ViT trên HH | 0.897 | 0.898 | 0.838 | 0.826 | 0.873 | 0.921 | 0.898 | 0.903 | 0.883 | 0.806 | 0.911 | 0.907 | 0.900 | 0.965 |
| VIT2_npr_deb_full_s0 | GĐ2 ViT trên NPR | 0.906 | 0.932 | 0.874 | 0.758 | 0.962 | 0.849 | 0.982 | 0.986 | 0.944 | 0.937 | 0.699 | 0.948 | 0.885 | 0.864 |
| VIT2_fft_deb_full_s0 | GĐ2 chỉ Fourier (không thân ViT) | 0.766 | 0.757 | 0.761 | 0.697 | 0.727 | 0.805 | 0.781 | 0.804 | 0.663 | 0.662 | 0.797 | 0.948 | 0.665 | 0.812 |
| VIT2_clip_deb_full_s0 | GĐ2 chỉ CLIP (không thân ViT) | 0.930 | 0.989 | 0.924 | 0.825 | 0.973 | 0.888 | 0.993 | 0.994 | 0.925 | 0.979 | 0.866 | 0.946 | 0.908 | 0.831 |
| VIT3_all_erm_full_s0 | GĐ3 ViT + tất cả đặc trưng, ERM | 0.888 | 0.910 | 0.859 | 0.735 | 0.978 | 0.797 | 0.993 | 0.993 | 0.946 | 0.981 | 0.754 | 0.894 | 0.758 | 0.783 |
| VIT1_rgb_raw_full_s0 | GĐ1 ViT chỉ RGB (dữ liệu gốc) | 0.793 | 0.791 | 0.791 | 0.683 | 0.969 | 0.616 | 0.999 | 0.998 | 0.887 | 0.991 | 0.440 | 0.745 | 0.618 | 0.663 |
| VIT3_all_vrex_select_full | GĐ3 chọn cổng + V-REx | 0.948 | – | 0.946 | 0.875 | 0.933 | 0.963 | 0.960 | 0.969 | 0.893 | 0.912 | 0.956 | 0.990 | 0.941 | 0.964 |
| VIT3_all_vrex_final_full_s0 | GĐ3 ViT + tất cả + V-REx (mô hình chính) | 0.966 | 0.979 | 0.966 | 0.907 | 0.955 | 0.978 | 0.985 | 0.990 | 0.891 | 0.952 | 0.981 | 0.991 | 0.962 | 0.979 |
| VIT0_vit_thuan_s0 | ViT thuần (ViT-S/16 pretrained, chỉ ảnh RGB, không đặc trưng/CLIP/cổng/MIL) | 0.947 | – | 0.938 | 0.782 | 0.989 | 0.906 | 0.998 | 0.998 | 0.968 | 0.993 | 0.871 | 0.902 | 0.916 | 0.934 |

## Thông tin train

| Run | Điểm VAL tốt nhất | Epoch tốt nhất | Ngưỡng VAL | Thời gian train (phút) | VRAM đỉnh (GB) | Nhóm giữ |
|---|---|---|---|---|---|---|
| VIT1_rgb_deb_full_s0 | 0.536 | 1 | 0.887 | 72 | 3.04 | 1 |
| VIT2_wpt_deb_full_s0 | 0.520 | 2 | 0.541 | 74 | 3.04 | 16 |
| VIT2_hh_deb_full_s0 | 0.542 | 2 | 0.687 | 72 | 3.03 | 1 |
| VIT2_npr_deb_full_s0 | 0.542 | 1 | 0.724 | 72 | 3.05 | 1 |
| VIT2_fft_deb_full_s0 | 0.509 | 0 | 0.463 | 13 | 0.05 | 8 |
| VIT2_clip_deb_full_s0 | 0.610 | 2 | 0.535 | 122 | 3.50 | 1 |
| VIT3_all_erm_full_s0 | 0.517 | 1 | 0.603 | 80 | 3.02 | 28 |
| VIT1_rgb_raw_full_s0 | 0.532 | 2 | 0.755 | 311 | 3.20 | 1 |
| VIT3_all_vrex_select_full | 0.605 | 1 | 0.506 | 93 | 2.78 | 28 |
| VIT3_all_vrex_final_full_s0 | 0.639 | 1 | 0.418 | 166 | 3.02 | 26 |
| VIT0_vit_thuan_s0 | 0.569 | 2 | 0.738 | 22 | 2.44 | 0 |
