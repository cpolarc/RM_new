#!/usr/bin/env bash
# Run inside the released model directory. Supply the path to the extracted RM2027_Armor10K.
set -euo pipefail
DATA="${1:?请给出解压后的 RM2027_Armor10K 路径}"
test -s "$DATA/SHA256SUMS"
test -s "reproduction/yolo11n.pt"
for p in runs finals rois rois_b; do
    if [ -e "$p" ]; then echo "请使用新的工作目录，已有 $p" >&2; exit 2; fi
done
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=20261231
export YOLO_AUTOINSTALL=false
python "$DATA/verify_pack.py"
RAM=()
if [[ "${CACHE_TRAIN:-0}" = 1 ]]; then RAM=(--ram); fi
python -u -m train_quad.train --variant detail --lr 0.0018 --width 960 --batch 64 --epochs 54 --val-every 3 --workers 12 "${RAM[@]}" --pretrained reproduction/yolo11n.pt --out runs/detail960 --data "$DATA"
python -u -m train_quad.train --variant yolo11n --lr 0.0018 --width 960 --batch 64 --epochs 54 --val-every 3 --workers 12 "${RAM[@]}" --pretrained reproduction/yolo11n.pt --out runs/yolo11n960 --data "$DATA"
python -u -m train_quad.train --variant detail4 --lr 0.0018 --width 960 --batch 64 --epochs 54 --val-every 3 --workers 12 "${RAM[@]}" --pretrained reproduction/yolo11n.pt --out runs/detail4960 --data "$DATA"
python -u -m train_quad.train --variant detail --initial runs/detail960/last.pt --width 640 --batch 64 --epochs 18 --lr .00055 --warmup .75 --val-every 3 --workers 8 --balanced --out runs/detail640 --data "$DATA"
python -u -m train_quad.train --variant detail --initial runs/detail960/last.pt --width 960 --batch 64 --epochs 15 --lr .00038 --warmup .75 --val-every 3 --workers 8 --seed 20261230 --balanced --exposure --out runs/exposure960 --data "$DATA"
python -u -m train_quad.roi --out runs/glyph --epochs 24 --batch 512 --workers 5 --data "$DATA"
python -u -m train_quad.roi --cache rois_b --initial runs/glyph/glyph.pt --extra reproduction/RM2027_GlyphCalibration/supplement.npz --out runs/glyph_b --workers 4 --lr .0007 --batch 512 --epochs 10 --data "$DATA"
python -u -m train_quad.benchmark --weights runs/yolo11n960/best.pt runs/detail960/best.pt runs/detail4960/best.pt --widths 960 --iterations 400 --out finals/raw960 --data "$DATA"
python -u -m train_quad.speed --weights runs/detail960/best.pt runs/detail960/last.pt runs/detail640/best.pt runs/detail640/last.pt runs/exposure960/best.pt runs/exposure960/last.pt runs/yolo11n960/best.pt runs/yolo11n960/last.pt runs/detail4960/best.pt runs/detail4960/last.pt --head runs/glyph_b/glyph.pt --widths 640 960 1280 --iterations 400 --out finals/compare --workers 8 --data "$DATA"
python -u -m train_quad.stress --results finals/compare/results.json --out finals/challenge --n 24 --data "$DATA"
python -u -m train_quad.paired --results finals/compare/results.json --out finals/paired --data "$DATA"
echo "校验和验证集对照已完成。可根据新结果选择权重和阈值。"

