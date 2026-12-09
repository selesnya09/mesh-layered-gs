# FAST-LIVO2 Mesh 条件分层高斯渲染原型

这个工程把研究方案收敛成一条可以直接调试的最小链路：

`FAST-LIVO2 ROS bag -> 标准场景清单 -> 局部 Mesh -> Mesh 深度/置信度 -> 表面高斯初始化 -> 无门控/硬门控/软门控 -> 固定高斯预算训练与评测`

当前版本不重写 SLAM，也不要求修改 `gsplat` 的 CUDA 光栅器。Mesh 深度缓冲保持不可微，可微性只来自高斯中心投影、Mesh 深度采样和软可见性门控。这让第一轮实验可以在 RTX 3060 Laptop 6 GB 上先验证机制，再决定是否进入自定义 CUDA。

逐项安装和首次运行步骤见：[环境安装与首次运行](docs/INSTALL_AND_RUN.md)。

## 借鉴的开源项目

| 项目 | 在本原型中的作用 | 建议接入方式 |
| --- | --- | --- |
| [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2) | 固定 LiDAR 位姿、配准点云和多视角图像 | 只消费其 bag 输出或将位姿导出为本工程场景清单 |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | 可微 Gaussian 光栅化 | 固定高斯预算训练，门控后直接修改 opacity |
| [Open3D](https://github.com/isl-org/Open3D) | PoC Mesh、Mesh 采样、首命中深度 | 当前提供 Poisson 重建和 ray casting 后备路径 |
| [VDBFusion](https://github.com/ethz-asl/vdbfusion) | 有符号 TSDF 与更正式的局部 Mesh | 从 VDBFusion 导出 PLY/SDF，再把路径写入配置 |
| [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) | 表面高斯、法向对齐和 2DGS 基线 | 后续将本工程的软门控迁移到其 rasterizer |
| [SuGaR](https://github.com/Anttwo/SuGaR) | Mesh 表面绑定与几何正则参考 | 用于对比“只做 Mesh 初始化/约束”的已有收益 |
| [Gaussian Frosting](https://anttwo.github.io/frosting/) | 表面壳层和残差高斯 | 用于设计表面核心层与残差层，避免把固定三层写成创新 |
| [NeST-Splatting](https://zhangxin-cg.github.io/nest-splatting/) | 分层表面高斯与几何结构参考 | 重点比较分层角色分配，而不是只比较层数 |

## 环境配置

推荐使用 Ubuntu 22.04 + CUDA 12.4 的 WSL2 环境。FAST-LIVO2、2DGS 和自定义 CUDA 光栅器在 Linux 下更稳定。Open3D、数据转换和纯 NumPy 门控也可以在 Windows 原生运行，但 `gsplat` 的 CUDA 编译在 Windows 上更容易遇到 MSVC、CUDA Toolkit 和 PyTorch ABI 不匹配的问题。

本机当前配置是 RTX 3060 Laptop 6 GB。建议第一轮使用 `640x480` 左右、20 万至 40 万固定高斯、单场景短序列；不要一开始使用完整 1280x720、百万高斯和三次种子。

```bash
conda create -n meshgs python=3.10 -y
conda activate meshgs

# 选择与本机驱动兼容的 PyTorch CUDA wheel。以下是 CUDA 12.4 示例。
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124

pip install -e ".[train,bag,dev]"
python -m mesh_layered_gs.cli.doctor --config configs/fastlivo2_soft_gate.yaml
```

如果驱动程序或 CUDA wheel 版本不同，应以 [PyTorch 安装页面](https://pytorch.org/get-started/locally/) 为准。安装 `gsplat` 后先运行一个最小渲染检查，再开始 24 周实验。

Windows PowerShell 可设置：

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
```

Linux 可设置：

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## 数据约定

FAST-LIVO2 是建图系统，不是数据集名称。建议把本实验的数据基准写成“基于 FAST-LIVO2 输出的局部建图序列”，并固定以下约定：

- 相机坐标为 OpenCV 约定，`+x` 向右、`+y` 向下、`+z` 向前。
- `c2w` 是 camera-to-world 的 4x4 矩阵，不是 world-to-camera。
- 每帧图像和位姿的时间差默认不超过 30 ms。
- 训练、测试按连续时间段切分，中间保留 guard frames，避免近重复视角泄漏。
- LiDAR 点云已经位于 FAST-LIVO2 世界坐标系。
- 如果位姿话题输出的是 body/LiDAR 位姿，必须通过 `--pose-to-camera-json` 左乘 `body_to_camera` 变换，不能直接把外参当作输出位姿。

标准清单 `scene.json` 的最小结构如下：

```json
{
  "name": "fastlivo2_scene",
  "camera": {
    "width": 1280,
    "height": 720,
    "fx": 800.0,
    "fy": 800.0,
    "cx": 640.0,
    "cy": 360.0
  },
  "splits": {
    "train": ["000000"],
    "test": ["000500"]
  },
  "frames": [
    {
      "id": "000000",
      "image": "images/000000.png",
      "lidar_points": "lidar/000000.npz",
      "c2w": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    }
  ]
}
```

## 从 FAST-LIVO2 bag 导出

先查看实际话题名，避免把不同传感器驱动的命名写死：

```bash
rosbag info path/to/sequence.bag
```

准备 `camera.json`：

```json
{"fx": 800.0, "fy": 800.0, "cx": 640.0, "cy": 360.0}
```

消息格式本身没有提供系统需要的 `pose_to_camera` 时，提供 4x4 文本矩阵；如果位姿已经是 OpenCV 相机位姿，使用单位矩阵。

```bash
mlgs-export-bag \
  --bag data/raw/fastlivo2_sequence.bag \
  --output data/fastlivo2_scene \
  --image-topic /camera/image_raw \
  --pose-topic /odometry \
  --cloud-topic /cloud_registered \
  --camera-json data/camera.json \
  --pose-to-camera-json data/body_to_camera.txt \
  --test-ratio 0.2 \
  --guard-frames 10 \
  --cloud-every 1
```

脚本支持 ROS1/ROS2 bag 的常见 `sensor_msgs/Image`、`sensor_msgs/CompressedImage`、`sensor_msgs/PointCloud2`、`nav_msgs/Odometry` 和 `geometry_msgs/PoseStamped`。真实话题和消息类型仍需按采集系统确认。

## 重建局部 Mesh

正式研究分支建议使用 VDBFusion：将训练段 LiDAR 扫描按固定位姿融合，导出局部 Mesh PLY 和 SDF。留下测试段的 LiDAR 扫描，用于点云到 Mesh 距离和缺面检查。

本工程同时提供 Open3D Poisson 后备路径，用于快速联调。它不是替代 TSDF 的正式方法，但能先检查投影、尺度和深度约定是否正确。

```bash
mlgs-build-mesh \
  --manifest data/fastlivo2_scene/scene.json \
  --split train \
  --output data/fastlivo2_scene/mesh/scene.ply \
  --voxel-size 0.04 \
  --poisson-depth 9
```

得到 VDBFusion 结果后，只需要把配置中的 `mesh.path` 指向导出的 PLY。

## 预计算 Mesh 深度

Mesh 深度图使用相机 ray casting 的首次命中深度。由于像素射线方向设置为 `(u, v, 1)`，返回的 ray parameter 就是相机 `z` 深度。置信度由局部邻域深度支持、深度连续性和有效命中构造。

```bash
mlgs-mesh-depth --config configs/fastlivo2_soft_gate.yaml
```

缓存文件位于 `data/fastlivo2_scene/mesh_depth/<frame_id>.npz`，包含 `depth` 和 `confidence`。后续应替换为 VDBFusion 的 TSDF weight、点密度和法向一致性置信度。

## 训练与对照

三个配置共享相同的 Mesh 表面初始化、图像缩放、迭代数和高斯预算：

```bash
mlgs-train --config configs/fastlivo2_none.yaml
mlgs-train --config configs/fastlivo2_hard_gate.yaml
mlgs-train --config configs/fastlivo2_soft_gate.yaml
```

也可以一次运行核心矩阵：

```bash
bash scripts/run_core_matrix.sh
```

Windows PowerShell：

```powershell
.\scripts\run_core_matrix.ps1
```

软门控的核心实现位于 `src/mesh_layered_gs/visibility.py`：

```text
margin = base_margin + (1 - confidence) * uncertainty_margin
gate   = sigmoid((mesh_depth + margin - gaussian_depth) / temperature)
alpha  = base_alpha * gate
```

置信度低时，允许的深度范围更大；没有 Mesh 命中的像素不产生遮挡。硬门控使用相同 margin，但通过阶跃函数得到 0/1，因此不可微。

确认门控有稳定收益后，再加入残差层：

```bash
mlgs-train --config configs/fastlivo2_soft_gate_residual.yaml
```

当前残差层是沿 Mesh 法向在窄带内采样，用于验证“表面核心 + 残差壳层”；它还不是最终的置信度驱动容量分配，也没有实现完整三层密度控制和 CUDA 合并。

## 噪声 Mesh 消融

真实 Mesh 噪声没有像素级真值，建议在真实缓存上做受控退化：

```bash
mlgs-corrupt-depth \
  --input data/fastlivo2_scene/mesh_depth \
  --output data/fastlivo2_scene/mesh_depth_noise_3cm \
  --mode noise \
  --magnitude-m 0.03
```

然后复制软门控配置，将 `mesh.depth_cache` 指向退化目录，再分别训练硬门控和软门控。建议至少覆盖：

- 3 cm 深度噪声和 8 cm 深度偏置；
- 20% 随机缺面；
- 边缘处保留、局部区域完全缺失；
- 干净 Mesh 与退化 Mesh 的同预算比较。

## 代码结构

```text
src/mesh_layered_gs/
  fastlivo_export.py       ROS bag 到标准场景
  build_mesh.py            Open3D Poisson 后备 Mesh
  mesh_depth.py            Mesh 深度与置信度
  mesh_init.py             表面/残差高斯初始化
  visibility.py            硬门控、软门控和可微投影
  trainer.py               固定预算训练、评测和 checkpoint
  metrics.py               PSNR、SSIM、针状比例等
  corruption.py            Mesh 深度噪声/偏置/缺面
  cli/                     命令行入口
```

## 测试

纯 NumPy 单元测试不依赖 CUDA：

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

当前环境完成了包编译、门控、四元数和 PointCloud2 解码测试；GPU 训练需要先在目标机器安装匹配的 PyTorch、CUDA Toolkit 和 `gsplat` 后运行。

## 当前边界

这个原型是固定高斯预算的机制验证版本，不包含 3DGS adaptive densification、完整 2DGS rasterizer、VDBFusion 内部 API 调用、自动 LiDAR 可见性遮挡检查或自定义 CUDA 合并。实验时应优先保证：

1. 相机/LiDAR 坐标和时间同步正确；
2. Mesh 深度缓存与训练分辨率严格一致；
3. 所有对照使用相同高斯预算和迭代数；
4. 先证明软门控在退化 Mesh 上优于硬门控，再扩大层数和工程复杂度。
