# 技术札记

README 只保留项目级信息，这里放各应用的实现细节和数据来源。

## Kerr–Newman 黑洞光线追踪

`apps/Unpolished/Lensing.py` 对画布上的每个像素反向积分一条 Kerr–Newman
零测地线，而不是贴图。取 G = c = M = 1，自旋 a = J/M、电荷 Q/M 由滑杆调节，
要求 a² + Q² < 1；a = Q = 0 退化为史瓦西黑洞。

GPU 内核在 Kerr–Schild 笛卡尔坐标中用 RK4 积分位置和动量，避免 Boyer–Lindquist
极轴上的 1/sin²θ 奇点。相机使用零角动量观测者（ZAMO）局部标架；吸积盘是赤道面
内的中性顺行圆轨道薄盘，多普勒增亮、引力红移和参考系拖曳同时生效，颜色取
gT_emit 的 Planck 黑体色。

CPU 参考解 `trace_kerr` 仍使用 BL 分离方程；GPU 与 CPU 结果用于回归测试。
界面可调自旋、电荷、质量、倾角、视场、盘内外缘、温度、不透明度、曝光和星密。

## Circulation 的地形与风场

- `assets/data/worldelev.npz`：ETOPO1（NOAA NGDC）1° 抽样，用于海拔配色、坡向阴影和合成风场的减速/绕流。
- `assets/data/worldmask.npz`：Natural Earth 720×360 海陆掩膜。
- `assets/data/wind_real.npz`：NCEP/NCAR Reanalysis 1 的 2015–2024 月平均 10 m 风，插值到 2.5° 网格；支持逐月播放、同月 Δ 和十年趋势。
- 重建脚本：`python tools/build_circulation_data.py`（NOAA ERDDAP / PSL，无需 API key）。
- 合成气压场是教学/对照模型，不含温度；真实风场来自再分析产品。

来源和引用见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

## Erosion 的土壤水与 CZM 干裂

- `support/physics/soil_water.py` 实现两层水量平衡：Green–Ampt 入渗、
  Penman–Monteith 蒸散、径流与下渗。
- `assets/data/czm_fields.npz` 保存 4 组 Voronoi 多边形 cohesive 网络的
  9 级裂缝场（4×9×320×320），由 `tools/build_czm_bank.py` 生成。
- 运行时按土壤平均收缩率在帧间插值；张开 τ≈240 min、闭合 τ≈900 min，
  降雨时裂缝逐渐变浅，不会一帧消失。
- 每次启动随机选一组图案；裂缝完全闭合后开启新一轮干燥时换组。

## Lenia 预设

- 预设画廊分“自定义”和“经典”两页，按环数/科分组。
- 当前预设库 340 个，其中 292 个经典形态解码自
  [Chakazul/Lenia](https://github.com/Chakazul/Lenia)（MIT）的 `Lenia-LifeForms.js`。
- 核函数与生长函数实现 Bert Chan 原版：`gaus`、`quad4`、`trap`、`stpz`、
  `bump4`、`life`、`bell(旧)`。
- 预设格式扩展为 16 个参数（末尾追加 `growth_type` / `kernel_type`）；
  旧的 14 参数预设自动补 0，行为不变。
- 自动搜索默认随机参数 + 随机画笔作画，不从小扰动开始；支持 `--mode mutate`。

## Schrödinger 的分裂步傅里叶与硬墙边界

- `support/physics/schrodinger_ssfm.py` 用分裂步傅里叶（Strang）推进
  i∂ψ/∂t = (-∇² + V)ψ：势能半步在实空间做，动能在 k 空间里精确乘
  exp(-ik²dt)。GPU 走 torch 的 cuFFT（complex64），没有 CUDA 时回退 NumPy。
- 硬墙边界用镜像网格实现：把 N×M 的矩形按奇/偶方式镜像成 2N×2M 的周期格，
  再做普通 FFT。奇镜像对应 Dirichlet（墙上 ψ = 0），偶镜像对应 Neumann
  （墙上 ∂ψ/∂n = 0）。对盒子的 sin/cos 本征模这个网格是精确的，所以动能一步
  没有色散误差；墙落在最外圈样本之外半格处。
- 势能也要偶镜像，否则奇/偶对称性会被破坏；V 改了才重建半步相位（相位在
  GPU 上生成，拖滑条时每次重建约 1 ms）。
- **两套离散的墙位置不同，这是有意的**：SSFM 用镜像网格，墙在最外圈样本之外
  半格处（等价于 DST-II / DCT-II，盒长 N 格）；RK4 用格点墙，Dirichlet 把
  格点 0、N-1 固定为 0、Neumann 让这两个格点作为自由度演化（盒长 N-1 格）。
  两个盒子在一个方向上差 1 格（0.09%）。选 SSFM 的布局是因为它对正弦/余弦
  本征模精确且能直接吃 2N 的 cuFFT；格点墙的谱方法需要 DST-I 和 2N-2 的
  非光滑长度。切换求解器时波函数会带过去，墙的位置差半格，其余一致。
- RK4 的子步只按**稳定**判据切，不按精度：沿虚轴的稳定函数满足
  |R(iy)|² = 1 − y⁶(8−y²)/576，|y| ≤ 2√2 稳定。`rk4_substep_plan()` 用
  λ_max = 8 + |V|max、留余量取 λ_max·Δt_sub ≤ 2.6，默认 Δt=0.2、|V|≤1 时
  m=1（和旧版一样的开销）。曾经试过按精度切（y ≤ 1，m=2），代价是每帧
  步数翻倍——把「每帧步数」拉大时帧率直接砍半，得不偿失；网格尺度的棋盘格
  模式（k≈π，非物理）本来就会被显式 RK4 的数值滤波压掉，y=1.6 时单步概率
  只剩 0.84。测试 `test_rk4_probe_checks` 里用解析式 |R(iy)|² 核对这个衰减，
  而不是把它当误差。子步上限 16 是给自定义强势能的保险；触顶时
  `rk4_substep_plan()` 返回 capped=True，状态栏标「精度限制已触顶」。
- **RK4 + Neumann 的范数要加权**：格点墙的差分矩阵在等权内积下不对称
  （L[0,1]=2、L[1,0]=1），乘上梯形权重（边格点 1/2、角点 1/4）才自伴。实测窄
  波包撞墙 750 步：等权和漂移 11%，加权范数只有 1.5e-7。所以 `compute_norm`
  按「RK4 + Neumann」选加权版本；SSFM（半格墙，中点积分）和 Dirichlet 仍用等权。
  注意切换求解器时显示范数可能小跳一下：两者积分的是各自离散的盒子（RK4 是
  N−1 格、SSFM 是 N 格），不是同一个积分区域，这不是不守恒。
- RK4 的中间场（y_temp*）在 Dirichlet 的墙格点上必须显式写 0：它们不在演化
  循环里，若上一次跑过 Neumann，边界会保留残值并被邻点的 stencil 当成 ghost
  读进去（表现为波包凭空获得速度）。现在的 update_psi 在同一遍循环里写边界。
- 切换求解器只在「真的从 SSFM 切回 RK4」时搬运 SSFM 的状态；只是改边界时
  不能把 `self.ssfm` 里的旧波函数灌回 Taichi（否则画面会回滚）。
- 重置波函数时也只有「RK4 + Dirichlet」才把最外圈清零：SSFM 的墙在半格之外，
  最外圈样本是物理区域内部的合法值，清零等于在盒子内部插一圈零。
- 代价是四倍网格，FFT 是热点：1080×540 在 RTX 4060 上一对 FFT 约 0.8 ms。
  一帧 12 步里，相邻两步的势能半步合并成整步（H·H = H²），只做 13 次复数
  乘法而不是 24 次，省约 2 ms；整帧从 ~19 ms 降到 ~16 ms，稳定在 60 fps 上限。
- 精度对比：RK4 是时间四阶、空间二阶；Strang 是时间二阶、空间谱精度。
  两者的误差来源不同，不能简单说谁更准——RK4 的时间误差小，但五点差分的
  色散误差 O(Δx²)；SSFM 的空间色散为零，但分裂误差 O(Δt²)。
- complex64 的 cuFFT 每步会丢 ~2e-7 的模（float64 的 NumPy 后端 400 步只丢
  1e-13）；`renormalize()` 每 16 帧把总概率拉回 set_psi 时的值（不是强制归 1，
  初始范数本来就是 0.01），修正量 1e-5 量级。
- 画面纹理用一个 u32/像素打包（`texture_output`），比 Vector(4,u8) 的
  `to_numpy` 快一倍；每帧 2.3 MB 的回传从 1.5–1.8 ms 降到 ~0.9 ms。
  势能着色是 `0.25·|V|`，|V| 大时会整屏刷白——「势能」组同一行的「隐藏势能」
  复选框把它关掉，只留波函数（`visualize(show_potential)` 在 kernel 里乘 0/1）。
- Taichi 的 kernel 是首次调用才 JIT 的：`update_psi` 第一次约 325 ms、
  `visualize` 约 50 ms、`compute_norm` 约 30 ms（`offline_cache=False`，每次
  启动都重新编译）。所以 `MainWindow.__init__` 在 `show()` 之前调
  `canvas.warm_up()` 跑掉一帧、再 `initialize()` 复原，否则第一个可见帧会
  卡 ~0.4 s（就是“第一次运行卡一下”）。代价是窗口出现晚 ~0.5 s。
- torch 在**模块导入时**就在后台线程开始导入，和 `ti.init`（~2 s）、kernel
  预热重叠；`MainWindow.__init__` 结束前 join（超时 10 s 就放行，第一次切
  SSFM 时主线程再补导）。这样动画开始后不会再出现导入/GIL 抖动——实测窗口
  出现后 8 s 内最大帧 12 ms；第一次切 SSFM 约 156 ms。总启动比原来多 ~0.9 s。
- 控件面板 330 宽、按「控制 / 求解器 / 势能 / 初始波包」排列，1400×560 窗口下
  全部可见（不需要滚动条）；画布约 1050×526，接近原生 1080×540 的 2:1。
- 回归测试 `tests/test_schrodinger_ssfm.py`：SSFM 的本征模对照解析相位、酉性、
  撞墙反射、双后端一致、分组步与单步一致；RK4 在子进程（含离屏 Qt）里验证
  sin/cos 本征模对照**离散**本征值（钉住墙在格点上的约定）、Neumann 的加权
  范数、近 Nyquist 本征模的单步振幅/相位、RK4→SSFM→RK4 后再改边界不回滚、
  显示范数选对了加权版本，并把同一个自由波包的 RK4 轨迹与 SSFM 对照
  （差异 <2%，中心差 <1 格）。

## 启动与导入优化

- 每个应用只导入自己需要的层：`qt_base`、`numpy_base`、`taichi_base`、
  `numba_base`、`opengl_base`、`mp_base`。
- 缩略图首次绘制时用 `QImageReader` 懒加载。
- Numba 磁盘缓存放在 `runtime/numba_cache/<入口脚本>/`，避免不同入口的
  编译缓存串味；只读安装回退到系统临时目录。
- 子进程就绪标记 + 日志轮转，避免固定的 6 秒等待和崩溃后无日志。
- 分形拖动先出 1x 预览，停手 180 ms 后按所选 AA 精修。
