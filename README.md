# CLE53 三维高斯外观重建

使用懂车帝同一组哑光石墨灰 Mercedes-AMG CLE 53 的 36 张环视图，完成 ALIKED + LightGlue 特征匹配、COLMAP 相机恢复、Brush 两阶段训练与离线交互展示。

![最终模型的四个角度](final_views.jpg)

## 下载与查看

[完整数据与模型 v1.0](https://github.com/Shen0925/cle53-gaussian-reconstruction/releases/tag/v1.0) · [复现说明](REPRODUCING.md) · [数据文件与 SHA-256](ASSET_MANIFEST.json)

下载 `cle53-assets-v1.zip` 并解压。用 Edge 或 Chrome 打开 `open_model.html`，或用 Brush 等高斯查看器打开 `models/final_16000.ply`。数据包包含原图、训练图、COLMAP 稀疏模型、第一阶段与最终模型、离线 HTML、检查渲染和查看器依赖。

数据包 SHA-256：`888da1105ba00c730023f9fbd43b561ddf1b004b21bbfdc29ea5ab6dcfe442ef`。

## 实验结果

| 项目 | 结果 |
| --- | --- |
| 图像 | 36 张 2048×1365 原图，统一裁切为 1914×637 RGBA |
| 相机注册 | 36/36 |
| 稀疏点 / 初始化点 | 11,123 / 7,635 |
| 平均重投影误差 | 1.1119 像素 |
| 第一阶段外观留出 PSNR / SSIM | 25.4056 dB / 0.9211 |
| 最终模型 | 累计 16,000 步，200,000 个高斯 |
| 最终 PLY SHA-256 | 006a5b1fdf80cea2d43d1f250fe6cb8f2774f21589e442e9997b1f66080d7c8f |

第一阶段四张留出图不参与外观优化，但相机与几何仍使用全部图像，因此不是完全独立的几何测试。最终模型使用全部 36 图，新视角只做视觉检查。玻璃反射、细轮辐和遮挡处仍有模糊或重影，无完整内饰、底盘或真实尺度标定。

## 代码和记录

- [重建源码](reconstruct.py)、[数据整理](stage.py)、[检查视角](prepare_qa.py)、[成品打包](package_result.py)。
- [相机参数](cameras.json)、[训练配置](training_config.json)、[外观留出指标](holdout_evaluation.json)、[SfM报告](SfM报告.json)和运行日志。
- [查看器脚本](viewer.js)与 [HTML外壳](shell.html)；完整离线成品在 Release 中。
- 六幅报告插图与 [资产校验工具](verify_assets.py)、[训练目录准备工具](prepare_training.py)。

## 来源

图片来自 [懂车帝 CLE AMG 车系](https://www.dongchedi.com/auto/series/6051)。第三方图片、车标与车辆外观的权利仍属于相应权利人，本项目没有对其另行授予许可。

[ALIKED](https://github.com/Shiaoming/ALIKED) · [LightGlue](https://github.com/cvg/LightGlue) · [COLMAP](https://colmap.github.io/) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/tree/v0.3.0) · [Three.js](https://threejs.org/) · [Spark](https://sparkjs.dev/)。第三方模块许可见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
