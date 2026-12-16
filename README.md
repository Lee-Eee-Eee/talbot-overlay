# Talbot Overlay

X 射线光栅干涉套刻仿真平台。给定上下两层铜标记、光路和已知位移，程序计算两组正交的相位步进图像，重建透射、微分相位和暗场，并从计数估计二维相对位移。浏览器界面和命令行共用同一套计算程序，推理在 CPU 上完成。

![候选试算、双向扫描、衬度与位移读数](docs/workstation.gif)

## 启动

测试环境为 Python 3.12、PyTorch 2.9.1 CPU。安装时需要联网，运行时使用仓库中的模型权重。下面的命令适用于 Windows PowerShell。

```powershell
git clone https://github.com/Lee-Eee-Eee/talbot-overlay.git
cd talbot-overlay
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python overlay.py gui
```

在 Linux 上用 `python3.12 -m venv .venv` 建立环境，将后续命令中的解释器换成 `.venv/bin/python`。在 macOS 上可直接安装 requirements.txt。只在本机访问。使用 `gui --no-browser` 可在终端查看本次访问地址。

## 复现演示

在浏览器中选择「演示算例」，运行仿真。也可以从命令行给出相同的 [JSON 配置](examples/demo.json)。

```sh
.venv\Scripts\python overlay.py run examples/demo.json
.venv\Scripts\python -m unittest -v test_overlay
```

上片沿 x 移动 8 nm，下片固定。双塔排序和贝叶斯优化从 32 对标记、8 组光栅构成的 256 个组合中试算 20 次，再生成两个方向各 11 帧的计数。固定随机种子 501 时，本次 CPU 算例的偏差约束读数约为 (9.35, −1.28) nm，39 个独立零位状态给出的判定阈值约为 8.98 nm。单次读数随光子噪声和工况变化，不能据此确定检出限。

## 参数与输出

| 键 | 含义 |
|---|---|
| design | gp 为双塔与贝叶斯优化，rl 为强化学习，ref8 为三短条配八组光栅，base 为固定基准 |
| split、index | held 为留出工况，shift 为外推工况。选型用 0–511，固定标记用 0–47 |
| dx、dy | 上层相对下层的位移分量，单位 nm |
| noise、seed | full 加入工艺、运动扰动和泊松计数，poisson 只加计数噪声，ideal 输出期望值 |
| dose、calibrate | 光子数倍率 1–8。启用标定时额外模拟 39 个零位状态，需要打开计数噪声 |
| params | 覆盖晶圆与光路参数。界面可导出对应 JSON |

运行记录在个人目录的 `xray_overlay/talbot-overlay/cases/` 下。每次运行保存输入 config.json、结果摘要 result.json 和数据 scan.npz。用 `numpy.load(path, allow_pickle=False)` 读取。

- counts、reference、air 分别为样品、独立零位样品、空场的 2 × 11 × 72 × 72 数组。物面采样间距为 1 µm。
- contrasts 的轴依次为扫描方向、衬度、纵坐标、横坐标。通道依次为透射率、步进相位差和可见度比。
- phys、unroll、recal、gain 分别为物理初估、普通展开、比例校准和偏差约束读数，按 x、y 排列，单位 nm。

## 计算模型

[波动传播](experiments/028_inverse_design)使用复透过率、菲涅耳传播和有限像元积分。源尺寸及源光栅的影响按等效角展宽处理。[选型与读数](experiments/050_adaptive)对局部响应进行噪声加权，扣除整体平移和曝光变化，用最弱方向的标准差下界比较设计。选型使用周期小窗口，入选后在有限视场上重新成像。读数器使用独立零位和步进信号，保留均值及前三阶谐波，三轮更新二维位移。

[运行入口与模型](experiments/052_workstation)包含冻结权重、候选版图索引和种子。选型按需计算光学响应。读数网络以三短条为训练基准，跨标记泛化和实片量测精度仍需独立验证。仓库提供仿真与推理所需文件，训练集和整批试算标签未随包分发。
