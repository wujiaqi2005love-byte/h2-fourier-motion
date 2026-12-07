<p align="center"><a href="README.md">English</a> · <b>简体中文</b></p>

# H2 傅里叶运动预测

**两个离线 PyTorch 模型，从最近的观测预测整段机器人动作。** ATFML 用自适应时频融合预测七轴关节角。末端傅里叶模型输出少量系数，再合成整条未来 XYZ 曲线。

[模型架构](#architecture) · [实验效果](#results) · [快速运行](#quickstart) · [数学原理](#mathematical-details) · [代码导航](#files)

<a id="architecture"></a>
## 模型架构

![ATFML 双分支关节角预测和末端傅里叶曲线预测架构](assets/architecture-zh.png)

| 模型 | 核心设计 | 输出 |
| --- | --- | --- |
| **ATFML v1** | 时域 Transformer 和 DCT Transformer 读取同一段历史。时域信息参与汇总频率特征，门控对每个未来步混合两条预测轨迹。 | 20 帧 × 7 关节轴 |
| **末端傅里叶模型** | 历史 MLP 输出线性漂移和正弦、余弦系数，再用固定基合成完整开放曲线。曲线在零时刻经过最后观测位置。 | 20 帧 × XYZ，K = 3 时由 21 个数合成 |

<a id="results"></a>
## 实验效果

主实验来自 H2 左臂拨杆任务的 **107 段本地录制**。下列结果使用 **17 段留出录制、1,386 个窗口**，采样率 30 Hz，观测 32 帧预测未来 20 帧。训练模型取种子 21、37 的均值。关节角和末端位置使用不同单位，分别汇报。

![H2 留出录制上的关节角和末端位置预测基准](assets/benchmark-zh.png)

### 关节角预测

| 模型 | 角度 RMSE ↓ | 第 20 步 RMSE ↓ | 速度 RMSE ↓ |
| --- | ---: | ---: | ---: |
| 时域 Transformer | 2.142° | 3.583° | 18.85 °/s |
| DCT Transformer，K = 4 | 2.336° | 3.729° | **9.05 °/s** |
| DCT Transformer，K = 8 | 2.407° | 3.845° | 10.81 °/s |
| 固定融合 | 2.057° | **3.408°** | 13.95 °/s |
| **ATFML v1** | **2.050°** | 3.415° | 14.45 °/s |

ATFML 的角度 RMSE 比时域 Transformer **低 4.3%**。相对固定融合的差值是 **−0.006°**，按录制配对的 bootstrap 95% 区间为 **[−0.022°, +0.012°]**。本次实验尚无法确认自适应池化与门控的额外收益。

### 末端 XYZ 预测

| 模型 | 位置 RMSE ↓ | 速度 RMSE ↓ | 轨迹输出值 |
| --- | ---: | ---: | ---: |
| 直接 XYZ，相同编码器 | **17.91 mm** | 96.59 mm/s | 60 |
| **漂移 + 傅里叶，K = 3** | 18.23 mm | **89.78 mm/s** | **21** |
| 纯傅里叶，K = 6 | 18.36 mm | 189.57 mm/s | 39 |
| NLinear，逐轴 | 25.17 mm | 113.65 mm/s | 60 |
| DLinear，逐轴 | 25.38 mm | 129.07 mm/s | 60 |

在相同历史编码器下，傅里叶头把输出值减少了 **65%**，速度 RMSE 下降约 **7%**，位置 RMSE 增加 **0.32 mm**。NLinear 和 DLinear 使用相同的 H2 训练窗口，采用在独立验证集上选出的通道配置。 [LTSF-Linear 上游实现](https://github.com/cure-lab/LTSF-Linear)

![关节与末端预测样例，阴影区域为推理时未观测的未来](assets/trajectories-zh.png)

*每项任务展示一个轴，数值为相对最后观测点的位移。样本根据归档轨迹的运动幅度选取。*

### 整段曲线重建

| 保留谐波对数 K | 纯傅里叶 RMSE | 漂移 + 傅里叶 RMSE |
| ---: | ---: | ---: |
| 4 | 27.10 mm | 19.63 mm |
| 8 | 14.89 mm | 9.62 mm |
| 16 | 9.40 mm | **4.90 mm** |

![末端曲线重建与迭代调整傅里叶系数的误差曲线](assets/whole-curve-fit-zh.png)

整段重建时优化器可见全部参考点。图中的 299 帧样例使用漂移 + 8 对谐波，经过 14 次接受的系数更新，RMSE 从 **212.90 mm** 降至 **3.88 mm**。未来预测时模型只接收前 32 帧历史。

<a id="quickstart"></a>
## 1. 快速运行

验证环境为 Python 3.13 与 CPU 版 PyTorch。仓库提供可独立运行的合成数据入口。

~~~shell
python -m venv .venv
~~~

Windows PowerShell 激活命令为 `.\.venv\Scripts\Activate.ps1`，Linux 或 macOS 为 `source .venv/bin/activate`。激活后安装依赖：

~~~shell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
~~~

在 macOS 可用 **python -m pip install torch** 安装适用于本机的 PyTorch。

~~~shell
# 快速验证关节角训练与可视化
python train.py --synthetic --out runs/joints_smoke --epochs 1 --seeds 21
python plot.py runs/joints_smoke

# 快速验证末端拟合、预测训练与可视化
python ee_fourier.py --synthetic --out runs/ee_smoke --epochs 1 --seeds 21
python plot_ee_fourier.py runs/ee_smoke
~~~

实测使用本地 H2 LeRobot v2.1 ZIP。把 **path/to/h2-recordings.zip** 换成可访问的归档：

~~~shell
python train.py --zip "path/to/h2-recordings.zip" --out runs/joints_h2 --epochs 16 --seeds 21 37
python plot.py runs/joints_h2

python ee_fourier.py --zip "path/to/h2-recordings.zip" --out runs/ee_h2 --epochs 18 --seeds 21 37
python plot_ee_fourier.py runs/ee_h2
~~~

训练目录须使用新名字，绘图结果在对应运行目录的 **figures/** 下。仓库内有源代码、合成数据生成器和实测汇总。H2 原始录制、视频、逐帧实测轨迹与训练权重保存在本地。

<a id="data"></a>
## 2. 数据和训练协议

在 30 Hz 下，从一段连续录制中取 **52 帧**。前 **32 帧**供模型读取，后 **20 帧**用来监督和打分。最后一个预测点距最后观测约 **0.667 s**。步长为 4 帧，窗口只在同一连续段内滑动。有效性筛选检查所用字段、原始和导出帧号、分段 ID 与时间间隔。

| 任务 | 用到的 Parquet 字段 | 初始单位 | 输出 |
| --- | --- | --- | --- |
| 七轴关节角 | observation.left_arm.q | rad | 未来 20 帧 × 7 轴 |
| 末端三维曲线 | observation.left_arm.ee_pose_C 的齐次矩阵平移列 | m | 未来 20 帧 × XYZ |

末端字段来自实测七轴关节位置的正运动学，表达在归档定义的躯干坐标系中。末端实验只评价平移三轴。加载器逐段读取 ZIP 内的 Parquet，视频和控制指令不参与预测。每个字段要求对应有效标记，以及帧索引、时间戳、分段和原始栅格信息。

实测归档含 **107 段、40,853 帧**。以固定种子 42 按整段录制划分，训练/验证/测试分别是 **74/16/17 段**和 **5,312/1,141/1,386 个窗口**。先从训练历史估计各轴均值和标准差，再用同一变换处理所有集合。模型用标准化空间 MSE 更新参数，按物理单位的验证 RMSE 选择权重。训练种子为 21 和 37，使用 AdamW、0.002 初始学习率、下限 0.0002 的余弦衰减、0.001 权重衰减及梯度裁剪 1.0。批量为 128。

<a id="mathematical-details"></a>
<a id="fourier"></a>
## 3. 数学基础

### 3.1 从采样序列到频率系数

以单个坐标为例，采样后的角度或位置记为 $x[n]$ ，该序列的离散傅里叶变换（DFT）为：

$$
X_k=\sum_{n=0}^{N-1}x[n]\,e^{-i2\pi kn/N},\qquad
x[n]=\frac{1}{N}\sum_{k=0}^{N-1}X_k\,e^{i2\pi kn/N}.
$$

每个 $X_k$ 描述一种离散频率在序列中的分量。对实值轨迹，也可等价地用一组正弦和余弦的实系数表示。振幅和相位由一对正余弦系数共同决定。保留全部基可以完整还原原序列。截断后只保留所选基能表达的形状。

### 3.2 ATFML 使用的正交 DCT-II

令 $N$ 为窗口长度、 $K$ 为保留系数数目，基矩阵 $D_{N,K}$ 的第 $k,n$ 个元素为：

$$
D_{N,K}[k,n]=\gamma_k\cos\!\left[\frac{\pi k(n+1/2)}{N}\right],\quad
\gamma_0=N^{-1/2},\quad \gamma_{k>0}=(2/N)^{1/2}.
$$

 $k$ 从 0 到 $K-1$ ， $n$ 从 0 到 $N-1$ 。 $k=0$ 表示常量项。用 $C=D_{N,K}X$ 把多关节轨迹映射到系数，用 $\widehat X=D_{N,K}^{\mathsf T}C$ 把它还原。 $K=N$ 时可逆。 $K<N$ 时得到投影近似。DCT 和末端模型所用的正弦/余弦实傅里叶基采用不同的边界表示。

<a id="atfml"></a>
## 4. 模型一 · ATFML 七轴关节轨迹预测

### 4.1 样本与参考点

将关节角标准化为 $X$ ，以最后一帧 $a=X_{31}$ 为参考，历史相对位移为 $U=X-a$ 。批量大小为 $B$ 时，输入 $X$ 的形状为 **[B, 32, 7]**，未来输出为 **[B, 20, 7]**。

~~~text
历史关节角 [B,32,7] → 减去观察末帧
  ├─ 时间变化 → 时域 Conv + Transformer → 位移 T [B,20,7]
  └─ 历史 DCT → 频域 Transformer → 时域条件池化
                              → 未来系数 [B,K,7] → 逆 DCT → 位移 F [B,20,7]
两分支摘要 → 逐未来步的门值 → 混合位移 → 加回观察末帧 → 未来关节角
~~~

### 4.2 时域分支

每帧拼接相对位置 $U$ 、4 倍后向一阶差分、8 倍二阶差分，得到 21 维输入。差分仅使用已观测帧，这里的 4 和 8 为特征缩放。将每帧投影到 32 维并加入三点一维残差卷积、可学习的帧位置向量，再送入一层四头 Transformer 编码层（前馈宽度 64、GELU、dropout 0.05）。最后一个时间 token 即时域摘要 $z_T$ ，线性头直接产生 $T\in\mathbb R^{20\times7}$ 。

### 4.3 频域分支与选择权重

先计算历史系数 $C_X=D_{32,K}U$ ，其中每行包含同一个余弦基上的七关节系数。每行成为一个频率 token，线性投影和加上频率索引向量后，经频域 Transformer 得到 $f_k$ 。时域摘要生成查询向量 $r=W_qz_T+b_q$ 。对每个频率 token 计算 $s_k$ ，然后进行 softmax 池化：

$$
s_k=w^\top\tanh(f_k+r),\qquad
\alpha_k=\frac{\exp(s_k)}{\sum_j\exp(s_j)},\qquad
z_F=\sum_k\alpha_k f_k.
$$

默认 $K=8$ 。 $\alpha$ 是编码特征的池化权重。线性头由 $z_F$ 预测未来矩阵 $\widehat C_Y\in\mathbb R^{K\times7}$ ，使用长度 20 对应的 DCT 基重建：

$$
F=D_{20,K}^{\mathsf T}\widehat C_Y.
$$

历史基与未来基分别采用 32 和 20 帧长度。推理时的未来系数由历史生成。

### 4.4 门控与目标函数

将两个 32 维摘要拼接，经 **64 → 32 → 20** 的 MLP 及 sigmoid 产生 $g_h\in[0,1]$ 。一个样本有 20 个门，每个未来时刻对七个关节共享其门值：

$$
\widehat X_{h,j}=a_j+g_hT_{h,j}+(1-g_h)F_{h,j},\qquad
\mathcal L_{\rm joint}=\frac{1}{B H J}\sum_{b,h,j}(\widehat X_{b,h,j}-Y_{b,h,j})^2.
$$

例如，同一步两分支预测肘关节位移 5° 和 2°，时域门值为 0.7，合成位移是 4.1°。误差通过逆 DCT 的线性矩阵乘法回传到频域头，通过混合运算回传到门控和时域头。固定融合对照将频率池化设为均值，时域门值固定为 0.5。另有纯时域、纯 DCT $K=4,8,16$ 、保持末帧和线性外推对照。

<a id="ee"></a>
## 5. 模型二 · 末端傅里叶曲线

### 5.1 整段拟合：把系数本身设为优化变量

给定连续录制的末端平移 $p_i\in\mathbb R^3$ ，将分段时间归一化到 $u_i\in[0,1]$ 。开放曲线版本对每轴拟合一个偏置、一个端到端漂移，以及 $K$ 对谐波：

$$
\widehat{\mathbf p}(u)=\mathbf c_0+u\mathbf d+
\sum_{k=1}^K\left[\mathbf a_k\sin(2\pi k u)+\mathbf b_k\cos(2\pi k u)\right].
$$

纯傅里叶对照去掉 $u\mathbf d$ ，其周期表示在 $u=0$ 与 $u=1$ 取值相等。漂移项允许起终点相差 $\mathbf d$ 。频率索引固定，优化的是三轴各自的系数。堆叠出设计矩阵 $\Phi$ 后，以三维位置的平均平方误差为目标：

$$
\mathcal L_{\rm fit}(C)=\frac{1}{3N}\|\Phi C-P\|_F^2,\qquad
\nabla_C\mathcal L_{\rm fit}=\frac{2}{3N}\Phi^{\mathsf T}(\Phi C-P).
$$

实现以参考点为原点、将系数初始化为零，再用 L-BFGS 迭代优化。固定基与平方损失构成线性最小二乘问题，代码同时计算直接最小二乘解，检查迭代结果。该实验的拟合器可见整段参考轨迹。

### 5.2 未来预测：让网络输出整条曲线的系数

共同历史编码器接收 **32 帧相对 XYZ、一阶差分和末帧绝对位置**。展平后为 195 维，经 **195 → 64 → 64** 的两层 MLP 编码。直接基线输出 $20\times3=60$ 个位移值。傅里叶模型用同一个编码器，预测的是轨迹系数。

开放曲线预测头取 $u_h=h/H$ ，其中 $H=20$ ，并使用锚定基：

$$
\widehat{\mathbf p}(u)=\mathbf p_{\rm last}+u\widehat{\mathbf d}+
\sum_{k=1}^K\big[
\widehat{\mathbf a}_k\sin(2\pi k u)+
\widehat{\mathbf b}_k(\cos(2\pi k u)-1)\big].
$$

当 $u=0$ 时，漂移与周期项均为零，曲线正好经过最后观测位置。 $K=3$ 时每轴输出 1 个漂移与 6 个谐波系数，一共 **21 个数**。式子可直接在标准化前后等价使用，各轴反标准化由训练历史的尺度完成。纯傅里叶预测对照使用自由常量项与 $H$ 个周期采样位置。训练比较 $K=3,6$ 。

未来 XYZ 只用来计算训练损失。给定网络系数 $\widehat C_\theta$ ，误差先反传到合成矩阵的输出，再经 $\Phi^\mathsf T$ 传回系数头及历史编码器。该实验没有在测试时用真实未来拟合系数。直接基线与傅里叶版共享历史编码器、划分、训练轮数和验证准则。

## 评价范围

结果来自同一 H2 拨杆任务、一次录制划分和约 0.67 秒的预测范围。末端目标为 XYZ 平移。跨任务泛化、姿态预测及闭环控制没有纳入评估。

<a id="files"></a>
## 7. 代码导航

| 文件 | 用途 |
| --- | --- |
| data.py | H2 关节 Parquet 加载、训练合成数据与按录制划分 |
| models.py | DCT 基、时域/频域编码、系数头与自适应门控 |
| train.py / plot.py | 关节角训练、截断对照、测试与可视化 |
| ee_fourier.py | 末端 XYZ 加载、逐段系数优化与未来系数预测 |
| plot_ee_fourier.py | 三维拟合、系数更新曲线、逐轴预测与指标图 |
| requirements.txt | 数值、绘图与 Parquet 依赖 |

参考定义和对照架构见 [SciPy DCT-II](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dct.html)、[SciPy DFT](https://docs.scipy.org/doc/scipy/tutorial/fft.html)、[PyTorch Transformer 编码层](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html) 和 [LTSF-Linear](https://github.com/cure-lab/LTSF-Linear)。




