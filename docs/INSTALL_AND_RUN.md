# 环境安装与首次运行

本项目不是一个打开即运行的 EXE。完整训练需要四类输入：

1. Python 3.10 环境、PyTorch、`gsplat` 和 Open3D；
2. FAST-LIVO2 导出的图像、位姿与配准点云；
3. 从点云生成的局部 Mesh；
4. 与训练图像分辨率一致的 Mesh 深度缓存。

当前电脑已有 CUDA Toolkit 12.4 和 Conda，但没有安装 WSL，也没有检测到 Visual Studio C++ Build Tools。建议优先使用 WSL2；如果不想重启或安装 WSL，再使用 Windows 原生路线。

## 方案 A：WSL2 Ubuntu 22.04，推荐

管理员 PowerShell：

```powershell
wsl --install -d Ubuntu-22.04
```

安装完成后重启电脑，启动 Ubuntu，创建 Linux 用户名和密码，然后执行：

```bash
sudo apt update
sudo apt install -y build-essential git cmake ninja-build pkg-config \
  libgl1 libglib2.0-0 libgomp1
```

安装 Miniconda：

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda3"
"$HOME/miniconda3/bin/conda" init bash
exec bash
```

复制代码到 Linux home，避免直接在 `/mnt/d` 上运行 Python 环境：

```bash
mkdir -p "$HOME/code"
cp -r "/mnt/d/Userdata/Downloads/GS-LIVM-main/mesh_layered_gs" "$HOME/code/"
cd "$HOME/code/mesh_layered_gs"
```

创建环境：

```bash
conda create -n meshgs python=3.10 -y
conda activate meshgs
python -m pip install --upgrade pip setuptools wheel ninja
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[train,bag,dev]"
mlgs-check --config configs/fastlivo2_soft_gate.yaml
```

如果 `gsplat` 安装时要求本地编译，再安装 CUDA Toolkit 12.4，并确认：

```bash
which nvcc
nvcc --version
export CUDA_HOME=/usr/local/cuda-12.4
```

真实数据可以继续放在 Windows 的 D/F 盘，例如：

```bash
mkdir -p "$HOME/data"
ln -s "/mnt/f/datasets/fastlivo2" "$HOME/data/fastlivo2"
```

## 方案 B：Windows 原生

先在 Visual Studio Installer 中安装 **Visual Studio 2022 Build Tools**，勾选：

- Desktop development with C++;
- MSVC v143 compiler;
- Windows 10/11 SDK;
- C++ CMake tools for Windows.

然后以普通 PowerShell 运行：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows_native.ps1
```

脚本默认把 Python 环境建在 `F:\conda-envs\meshgs`，避免继续占用 D 盘。也可以手动执行：

```powershell
conda create -p F:\conda-envs\meshgs python=3.10 pip -y
conda activate F:\conda-envs\meshgs
python -m pip install --upgrade pip setuptools wheel ninja
pip install torch==2.5.1 torchvision==0.20.1 `
  --index-url https://download.pytorch.org/whl/cu124

$env:CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
$env:PATH = "$env:CUDA_HOME\bin;$env:PATH"

cd D:\Userdata\Downloads\GS-LIVM-main\mesh_layered_gs
pip install -e ".[train,bag,dev]"
mlgs-check --config configs\fastlivo2_soft_gate.yaml
```

## 准备数据

完整运行需要 FAST-LIVO2 bag。没有 bag 时，只能安装环境，不能完成建图训练。

目录建议：

```text
D:\Userdata\Downloads\GS-LIVM-main\mesh_layered_gs\
  data\
    raw\
      sequence.bag
    camera.json
    body_to_camera.txt
    fastlivo2_scene\
      scene.json
      images\
      lidar\
      mesh\
      mesh_depth\
```

第一次运行先查看话题：

```powershell
rosbag info data\raw\sequence.bag
```

把实际图像的 `fx/fy/cx/cy` 写入 `camera.json`。示例位于：

```text
examples\camera.json
```

如果位姿话题已经是 OpenCV 相机位姿，使用单位矩阵：

```powershell
Copy-Item examples\identity_pose_to_camera.txt data\body_to_camera.txt
```

如果位姿是 body 或 LiDAR 位姿，必须用 FAST-LIVO2 标定文件填写 `body_to_camera` 的 4x4 变换。

## 第一次完整运行

```powershell
conda activate F:\conda-envs\meshgs
cd D:\Userdata\Downloads\GS-LIVM-main\mesh_layered_gs

mlgs-export-bag `
  --bag data\raw\sequence.bag `
  --output data\fastlivo2_scene `
  --image-topic /camera/image_raw `
  --pose-topic /odometry `
  --cloud-topic /cloud_registered `
  --camera-json data\camera.json `
  --pose-to-camera-json data\body_to_camera.txt `
  --test-ratio 0.2 `
  --guard-frames 10
```

先用 Open3D Poisson 验证数据链路：

```powershell
mlgs-build-mesh `
  --manifest data\fastlivo2_scene\scene.json `
  --split train `
  --output data\fastlivo2_scene\mesh\scene.ply `
  --voxel-size 0.04 `
  --poisson-depth 9
```

生成 Mesh 深度与置信度：

```powershell
mlgs-mesh-depth --config configs\fastlivo2_soft_gate.yaml
```

查看配置文件中的路径，确认三个路径全部存在：

```text
scene.manifest
mesh.path
mesh.depth_cache
```

首次训练建议先把 `training.iterations` 改成 300，检查显存和渲染结果；确认能运行后，再改回 15000。

```powershell
mlgs-train --config configs\fastlivo2_soft_gate.yaml
```

结果保存在：

```text
runs\fastlivo2_soft_gate\
  initialization.npz
  model.pt
  metrics.json
  test_renders\
```

## 6 GB 显存设置

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
```

若训练 OOM：

```yaml
scene:
  image_scale: 0.375
gaussians:
  num_points: 120000
```

不要先通过减少训练视角或改变消融配置来省显存，否则实验对照会失效。

