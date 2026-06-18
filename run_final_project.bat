@echo off
echo Starting Final Project Experiments (SVD-HeteroFL Security)...
echo ===================================================

echo [1/3] Running E1: Clean HeteroFL (SVD Aggregation)
python svd_secure_heterofl.py --exp_name E1_Hetero_Clean --attack_alpha 0.0

echo [2/3] Running E2: High-Rank Hijack Attack (Alpha=10)
python svd_secure_heterofl.py --exp_name E2_Hetero_Attack --attack_alpha 10.0

echo [3/3] Running E3: Robust SVD Defense (Median + SVD)
python svd_secure_heterofl.py --exp_name E3_Hetero_Defense --attack_alpha 10.0 --use_defense

echo ===================================================
echo All experiments finished! Run plot_final.py to generate charts.
pause