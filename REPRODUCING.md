# 复现与文件对应

## 数据准备

从 [v1.0 发布页](https://github.com/Shen0925/cle53-gaussian-reconstruction/releases/tag/v1.0) 下载并解压数据包，解压后的目录记为 `ASSETS`。

```powershell
python verify_assets.py ASSETS
python prepare_training.py ASSETS work/data_holdout
python prepare_training.py ASSETS work/data_final --init-ply ASSETS/models/holdout_8000.ply
```

`raw_images/` 含 36 张原图；`training/` 含裁切后的 36 张 RGBA 图和 COLMAP 稀疏模型。两个 PLY 分别对应第 8,000 步外观留出模型和第 16,000 步全图精修模型。目录准备工具要求新的目标目录，以保留现有结果。

## Brush 训练

使用 Brush v0.3.0，在仓库根目录执行；将 `brush_app.exe` 替换为实际程序路径或加入 PATH。

```powershell
brush_app.exe work/data_holdout --total-steps 8000 --max-splats 180000 --sh-degree 3 --max-resolution 1914 --eval-split-every 9 --eval-every 2000 --eval-save-to-disk --export-every 4000 --growth-stop-iter 6000 --refine-every 100 --growth-select-fraction 0.15 --growth-grad-threshold 0.00002 --match-alpha-weight 0.3 --seed 42

brush_app.exe work/data_final --start-iter 8000 --total-steps 16000 --max-splats 200000 --sh-degree 3 --max-resolution 1914 --eval-every 4000 --eval-save-to-disk --export-every 4000 --growth-stop-iter 12000 --refine-every 100 --growth-select-fraction 0.15 --growth-grad-threshold 0.00002 --match-alpha-weight 0.3 --mean-noise-weight 5 --lr-mean 0.00001 --lr-mean-end 0.000001 --seed 42
```

第二阶段复用高斯参数，重新初始化优化器状态。完整参数见 [training_config.json](training_config.json)。执行第一条命令可重新训练第一阶段；第二个准备命令使用发布的第一阶段模型。如要评估新训练结果，应改为新生成的第一阶段 PLY。

## 从原图重新估计几何

`reconstruct.py`、`stage.py`、`prepare_qa.py` 和 `package_result.py` 是实际实验的过程源码，保留原实验的目录约定。运行前需在副本中调整 `W`、`ROOT`、`SOURCE`、`LIB` 及 vendor 路径。它们不是未经配置即可运行的安装包；迁移后的完整流程未重新训练验证。

原执行顺序为 `reconstruct.py prepare`、`features`、`match`、`map`、`stage.py`，然后两阶段 Brush 训练。特征匹配使用 PyTorch 2.7.1 / CUDA 12.8、官方 LightGlue 源码与预训练权重；几何使用 pycolmap 4.2.1；高斯训练使用 Brush v0.3.0 / Vulkan。第三方权重和完整软件环境不在数据包内。

## 指标解释

第一阶段留出 001、010、019、028，车身区域平均 PSNR 25.4056 dB、SSIM 0.9211。评价区域为 alpha>0.95 后向内腐蚀 3 像素，SSIM 为 11×11 高斯窗、标准差 1.5。几何仍使用全部图像，因此是外观留出验证。

最终模型全图精修后不继续沿用第一阶段的留出测试含义。新视角没有独立真值，未报告新视角 PSNR/SSIM。模型为高斯外观表示，不是可直接制造的 CAD 网格，没有真实尺寸标定。
