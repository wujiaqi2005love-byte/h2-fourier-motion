<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

# H2 Fourier Motion Forecasting

**Two offline PyTorch models that forecast a complete robot motion window from recent observations.** ATFML predicts seven joint angles with adaptive time–frequency fusion. The end-effector model predicts a compact Fourier representation of the entire future XYZ path.

[Architecture](#architecture) · [Results](#results) · [Quick start](#quick-start) · [Mathematical details](#mathematical-details) · [Code map](#code-map)

<a id="architecture"></a>
## Architecture

![Architecture diagrams for ATFML joint forecasting and end-effector Fourier forecasting](assets/architecture-en.png)

| Model | Key design | Output |
| --- | --- | --- |
| **ATFML v1** | A temporal Transformer and a DCT Transformer encode the same history. Time-conditioned frequency pooling summarizes the spectral tokens, and a learned gate blends the two predicted trajectories at every future step. | 20 frames × 7 joint angles |
| **End-effector Fourier** | A history MLP predicts a linear drift and sine–cosine coefficients. A fixed synthesis matrix reconstructs the entire open curve. The final observed position anchors the curve at time zero. | 20 frames × 3 coordinates, synthesized from 21 values when K = 3 |

<a id="results"></a>
## Results

The original H2 experiments used **107 local recordings** of one left-arm lever task. Results below are from **17 held-out episodes and 1,386 windows**, with 32 observed frames, 20 forecast frames and 30 Hz sampling. The trained models use the mean of seeds 21 and 37. Joint-angle and end-effector measurements use separate units and are reported separately.

![Held-out H2 benchmarks for joint-angle and end-effector position forecasting](assets/benchmark-en.png)

### Joint-angle forecasting

| Model | Angle RMSE ↓ | Final-step RMSE ↓ | Velocity RMSE ↓ |
| --- | ---: | ---: | ---: |
| Time Transformer | 2.142° | 3.583° | 18.85°/s |
| DCT Transformer, K = 4 | 2.336° | 3.729° | **9.05°/s** |
| DCT Transformer, K = 8 | 2.407° | 3.845° | 10.81°/s |
| Fixed fusion | 2.057° | **3.408°** | 13.95°/s |
| **ATFML v1** | **2.050°** | 3.415° | 14.45°/s |

ATFML reduced angle RMSE by **4.3%** relative to the time Transformer. The estimated ATFML–fixed-fusion difference was **−0.006°**, with an episode-paired 95% bootstrap interval of **[−0.022°, +0.012°]**. The adaptive pooling and gate did not show a clear additional gain in this experiment.

### End-effector forecasting

| Model | XYZ RMSE ↓ | Velocity RMSE ↓ | Output values |
| --- | ---: | ---: | ---: |
| Direct XYZ, same encoder | **17.91 mm** | 96.59 mm/s | 60 |
| **Drift + Fourier, K = 3** | 18.23 mm | **89.78 mm/s** | **21** |
| Pure Fourier, K = 6 | 18.36 mm | 189.57 mm/s | 39 |
| NLinear, per axis | 25.17 mm | 113.65 mm/s | 60 |
| DLinear, per axis | 25.38 mm | 129.07 mm/s | 60 |

Compared with the same encoder's direct XYZ head, the Fourier head predicted **65% fewer output values** and reduced velocity RMSE by about **7%**, with a **0.32 mm** increase in position RMSE. The NLinear and DLinear rows use the upstream architectures trained on the same H2 windows, with the output configuration selected on validation episodes. [LTSF-Linear implementation](https://github.com/cure-lab/LTSF-Linear)

![Held-out joint and end-effector examples with the unobserved forecast interval shaded](assets/trajectories-en.png)

*One channel per task is shown as displacement relative to the final observation. Examples were selected from recorded motion magnitude, independently of prediction error.*

### Whole-curve reconstruction

| Retained harmonic pairs K | Pure Fourier RMSE | Drift + Fourier RMSE |
| ---: | ---: | ---: |
| 4 | 27.10 mm | 19.63 mm |
| 8 | 14.89 mm | 9.62 mm |
| 16 | 9.40 mm | **4.90 mm** |

![End-effector curve reconstruction and error during iterative coefficient fitting](assets/whole-curve-fit-en.png)

The reconstruction optimizer sees every target point in the segment. In the pictured 299-frame segment, the drift-plus-Fourier fit with K = 8 converged from **212.90 mm** to **3.88 mm** after 14 accepted coefficient updates. The prediction experiment above only receives the 32-frame history at inference.

<a id="quick-start"></a>
## Quick start

Python 3.13 and CPU PyTorch were used for verification. Create a virtual environment with **python -m venv .venv** and activate it with `.\.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on Linux/macOS.

~~~shell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
~~~

On macOS, install the appropriate PyTorch package with **python -m pip install torch**.

~~~shell
# Joint-angle training and figures, using the built-in synthetic examples
python train.py --synthetic --out runs/joints_smoke --epochs 1 --seeds 21
python plot.py runs/joints_smoke

# End-effector curve fitting, forecast training, and figures
python ee_fourier.py --synthetic --out runs/ee_smoke --epochs 1 --seeds 21
python plot_ee_fourier.py runs/ee_smoke
~~~

For the real-data protocol, point the scripts at your local compatible H2 LeRobot v2.1 ZIP:

~~~shell
python train.py --zip "path/to/h2-recordings.zip" --out runs/joints_h2 --epochs 16 --seeds 21 37
python plot.py runs/joints_h2

python ee_fourier.py --zip "path/to/h2-recordings.zip" --out runs/ee_h2 --epochs 18 --seeds 21 37
python plot_ee_fourier.py runs/ee_h2
~~~

Use a fresh output directory for each training run. Artifacts are written under that run, and the plotting scripts write **figures/**. The repository includes the source and synthetic generators. H2 recordings, videos, per-frame telemetry and trained checkpoints are kept locally.

<a id="mathematical-details"></a>
## Mathematical details

### 1. Data, windows, and scaling

The joint task reads **observation.left_arm.q** in radians. The end-effector task reads the translation column of **observation.left_arm.ee_pose_C** in metres, derived by forward kinematics from measured arm angles in the dataset's torso frame. Each 52-frame window must stay within one continuous recording segment, pass validity checks, and have contiguous derived and original frame indices. The sliding stride is 4.

The 107 episodes are partitioned using split seed 42 into **74/16/17** train/validation/test episodes, or **5,312/1,141/1,386** windows. The mean and standard deviation of each channel are estimated from the training histories. Models train with normalized MSE and select checkpoints by validation RMSE in physical units. The optimizer is AdamW, with batch size 128, learning rate 0.002 annealed to 0.0002, weight decay 0.001, and gradient-norm clipping at 1.0.

### 2. Fourier and DCT representations

For N samples, the discrete Fourier transform expresses the sequence as weighted oscillations. Real-valued trajectories can equivalently be represented by real sine and cosine coefficients. Each pair describes the amplitude and phase of one harmonic.

$$
X_k=\sum_{n=0}^{N-1}x[n]e^{-i2\pi kn/N},\qquad
x[n]=\frac{1}{N}\sum_{k=0}^{N-1}X_ke^{i2\pi kn/N}.
$$

ATFML uses the orthonormal DCT-II. With window length N and K retained modes, define the rectangular basis:

$$
D_{N,K}[k,n]=\gamma_k\cos\!\left(\frac{\pi k(n+1/2)}{N}\right),
\qquad \gamma_0=N^{-1/2},\quad \gamma_{k>0}=(2/N)^{1/2}.
$$

The coefficient matrix is $C=D_{N,K}X$, and reconstruction is $\widehat X=D_{N,K}^{\mathsf T}C$. Keeping all N modes gives exact reconstruction up to numerical error. Keeping K fewer modes projects the sequence onto the retained basis. The end-effector model below instead uses an explicit real sine–cosine basis with an optional drift.

### 3. ATFML joint-angle model

**Reference pose.** The input has shape **[B, 32, 7]**. Normalize the recorded angles, set the last observation to $a=X_{31}$, and encode $U=X-a$.

**Temporal branch.** Concatenate $U$ with its first and second backward differences, scaled by 4 and 8 respectively. The resulting 21 features per frame are projected to width 32. A three-tap residual convolution precedes learned time positions and a four-head Transformer layer (feed-forward width 64, GELU, dropout 0.05). The final token $z_T$ feeds a linear head for $T\in\mathbb R^{20\times7}$.

**Frequency branch.** Form $C_X=D_{32,K}U$ with K = 8 by default. Each row is one token containing seven coefficients. Project the tokens, add learned frequency positions, and encode them with a Transformer to obtain $f_k$. The temporal context produces a query $r=W_qz_T+b_q$ and conditions softmax pooling:

$$
s_k=w^{\mathsf T}\tanh(f_k+r),\qquad
\alpha_k=\frac{e^{s_k}}{\sum_j e^{s_j}},\qquad z_F=\sum_k\alpha_k f_k.
$$

Here $\alpha_k$ pools encoded token features. The frequency head predicts future coefficients $\widehat C_Y\in\mathbb R^{K\times7}$ and uses the separate 20-frame basis to compute $F=D_{20,K}^{\mathsf T}\widehat C_Y$.

**Fusion and training.** A 64 → 32 → 20 MLP with sigmoid reads both branch summaries and emits a gate $g_h$ per future step, shared across joints at that step:

$$
\widehat X_{h,j}=a_j+g_h T_{h,j}+(1-g_h)F_{h,j},\qquad
\mathcal L=\frac{1}{BHJ}\sum_{b,h,j}(\widehat X_{b,h,j}-Y_{b,h,j})^2.
$$

The trajectory loss trains the branches and gate jointly, including gradients through the inverse DCT. Fixed fusion uses uniform spectral pooling and $g_h=0.5$. The pure time, pure DCT (K = 4, 8, 16), repeat-last and linear-extrapolation variants are additional baselines.

### 4. End-effector Fourier model

**Offline coefficient fitting.** Normalize continuous segment time to $u\in[0,1]$. Use a free offset and drift plus K real harmonic pairs:

$$
\widehat{\mathbf p}(u)=\mathbf c_0+u\mathbf d+
  \sum_{k=1}^{K}\left[\mathbf a_k\sin(2\pi k u)+\mathbf b_k\cos(2\pi k u)\right].
$$

For a sample matrix $P$ and design matrix $\Phi$, estimate the coefficients C by minimizing $\|\Phi C-P\|_F^2/(3N)$. The gradient is $2\Phi^{\mathsf T}(\Phi C-P)/(3N)$. L-BFGS starts from zero relative coefficients and is checked against a direct least-squares solution. Removing the drift imposes equal values at the endpoints of the normalized Fourier period.

**Trainable future head.** The MLP receives relative XYZ, backward differences and the final observed XYZ. It maps 195 flattened inputs through two 64-wide layers. The direct head emits 60 values. The drift-plus-Fourier head emits $3(1+2K)$ values and evaluates them on $u_h=h/20$:

$$
\widehat{\mathbf p}(u)=\mathbf p_{\rm last}+u\widehat{\mathbf d}+
\sum_{k=1}^K\left[\widehat{\mathbf a}_k\sin(2\pi k u)+
  \widehat{\mathbf b}_k\big(\cos(2\pi k u)-1\big)\right].
$$

At $u=0$ all displacement terms vanish. During training, the XYZ loss is backpropagated through the fixed synthesis matrix, so coefficient targets are unnecessary. The pure Fourier forecast baseline uses a free constant and 20 distinct sample points of one Fourier period. The comparison evaluates K = 3 and 6 using the same history encoder and split.

### Scope of evaluation

The held-out metrics characterize a single H2 lever task at a horizon of about 0.67 s. The end-effector target is XYZ translation. Generalization to new manipulation tasks, orientation prediction and closed-loop control remain outside the evaluated protocol. For transform definitions and layer details, see [SciPy DFT](https://docs.scipy.org/doc/scipy/tutorial/fft.html), [SciPy DCT-II](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dct.html) and [PyTorch TransformerEncoderLayer](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html).

<a id="code-map"></a>
## Code map

| File | Purpose |
| --- | --- |
| [data.py](data.py) | H2 Parquet loading, synthetic joint data, grouped window split |
| [models.py](models.py) | DCT basis, joint forecasting networks, and gate |
| [train.py](train.py) · [plot.py](plot.py) | Joint training, coefficient truncation studies, and evaluation plots |
| [ee_fourier.py](ee_fourier.py) | End-effector XYZ loading, whole-curve fitting, and forecast training |
| [plot_ee_fourier.py](plot_ee_fourier.py) | Fit diagnostics, forecasts, and end-effector metric plots |

