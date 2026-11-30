# Glance-Stream

**给实时视频流挂上一组常驻规则：一个小模型（0.8B，另有 4B）每半秒把所有是非规则一起判断一遍（评测中每条流 16 条），包括"之前发生过什么"这类跨时间的规则，需要时还给出规则所指那个人的框。**

[English](README.md) · [快速开始](#快速开始) · [v0.2 新特性](#v02-更新亮点) · [4B](#glance-stream-4b) · [规则](#规则) · [结果](#结果) · [已知局限](#已知局限) ·
Hugging Face 权重：[0.8B](https://huggingface.co/Vision-Decision/Glance-Stream-0.8B)、[4B](https://huggingface.co/Vision-Decision/Glance-Stream-4B) · [更新日志](CHANGELOG.md)

你给一段 30 fps 的视频挂上若干规则，例如：

- "现在有人在切菜吗"；
- "冰箱打开后 30 秒内必须关上"；
- "切菜前一分钟内必须洗过手"。

Glance-Stream 每 0.5 秒对所有规则同时给出一次判断。每条规则得到的是"此刻规则是否被违反"的分数，全部来自同一份流状态。连续两次读出超过阈值（或由 v0.2 的在线误报预算控制器判定）就触发报警。规则还可以带一段人物描述，这时会同时返回这个人在当前帧里的框。

每条规则都是从同一份流状态分叉出的短问题，不写回视频状态。在 22 条未见过的 EPIC-KITCHENS 长流上，单适配器规则训练后跨时间规则的误报在相同目标召回下从每规则·小时 289.9 次降到 173.4 次；v0.2 进一步升级了语法路由双通道适配器（`Bank-S` + `Bank-A` + 确定性滑窗环形队列）、在线报警预算控制器（`OnlineAlarmController`）以及单步融合快速 CUDA/Triton 引擎（`StaticStream`）。它是面向室内场景的非商用研究原型，不是零误报监控器。

![Glance-Stream-0.8B 在一段厨房视频上：四条常驻规则、报警和框（真实模型输出）](assets/demo.gif)

<sub>Glance-Stream-0.8B 以 30 fps 观看一段 36 秒的厨房视频，同时挂四条规则。画面是真实模型输出，由 [`examples/make_demo.py`](examples/make_demo.py) 渲染，原始读出在 [`assets/demo_predictions.json`](assets/demo_predictions.json)。条形是 p(yes)，竖线是 0.5 阈值；右侧曲线是历史；红色三角是报警。片中没有洗手，所以每段切菜都违反最后一条规则。有一次报警是错的：11.5 秒刚放下刀时，"holding a knife" 仍然报警。素材：Anna Shvets / Pexels（[Pexels License](https://www.pexels.com/license/)）。另有 [MP4](assets/demo.mp4)。</sub>

## 快速开始

```bash
pip install "glance-stream @ git+https://github.com/Vision-Decision/Glance-Stream"
pip install flash-linear-attention   # 可选，仅 CUDA：Gated-DeltaNet 快速内核
```

```python
from glance_stream import GlanceStream, Rule

# engine="auto" 在具备 CUDA + Triton 时自动启用快速融合引擎，在 CPU / macOS MPS 上平滑回退到 reference。
# routing="decoupled" 自动将持续状态规则路由至 Bank-S，将瞬时/滑窗/时限规则路由至 Bank-A + 确定性环形队列。
gs = GlanceStream.from_pretrained(
    "Vision-Decision/Glance-Stream-0.8B",
    engine="auto",                # "auto" | "fast" | "reference"
    routing="decoupled",          # "decoupled" (v0.2 多 Bank 路由) | "shared" (v0.1 单适配器兼容模式)
    alarm_budget_fa_per_h=None,   # 例如设为 6.0 即可启用 OnlineAlarmController 在线误报预算校准
)
mon = gs.monitor([
    Rule.now("someone is cutting vegetables"),
    Rule.must_follow("someone opens the fridge", "someone closes the fridge", within=30),
    Rule.now("someone is holding a knife", box="the woman holding a knife"),
])
def on_readout(r):                                  # 视频每推进 0.5 秒调用一次，边处理边输出
    for name in r.alerts:
        print(f"{r.t:.1f}s 报警 {name} p={r.p[name]:.2f}", r.boxes.get(name))

readouts = mon.run("kitchen.mp4", fps=30, callback=on_readout)   # 结束时也返回全部读出
```

首次调用会下载 Qwen3.5-0.8B（约 1.7 GB）以及当前启用的 Glance-Stream 适配器与框头（约 140 MB）。也支持直接调用 `GlanceStream("Vision-Decision/Glance-Stream-0.8B", ...)`。

在自己的视频上运行：

```bash
python examples/run_rules.py my_video.mp4                                     # 上面三条规则
python examples/run_rules.py my_video.mp4 --rules examples/kitchen_rules.json --out readouts.json
python examples/run_rules.py my_video.mp4 --engine fast --routing decoupled --alarm-budget 6.0
python examples/run_rules.py my_video.mp4 --rule "Is someone on the phone right now?"
python examples/make_demo.py my_video.mp4 readouts.json --out my_demo      # 生成 my_demo.mp4 / my_demo.gif
```

## v0.2 更新亮点

1. **快速静态融合引擎（`engine="auto" | "fast" | "reference"`，详见 [docs/ENGINE.md](docs/ENGINE.md)）。**
   `StaticStream` 使用寻址式环形 KV 槽位与固定地址 `fp32` Gated-DeltaNet 递归状态替代 `fork()` 窗口拷贝，在单次 CUDA Graph 前向中融合帧写入、多 Bank 规则提问与人物框读出（`CarrierRoutes` + `FastVision`），并可选开启 `{0, 16, 64}` 帧差跳算器（`DeltaPruner`）、保护 `fp32` 递归态的非对称权重压缩（`AsymmetricQuantLinear`）与多路错峰批调度（`StaggeredStreamScheduler`）。单张主流 GPU 即可跑满 4B + 16 规则 + 1 框 30 fps 实时流（0.8B 单卡可并发 8 路 30 fps）；无 CUDA/Triton 环境自动回退至 `"reference"`。
2. **语法路由多 Bank 适配器（`routing="decoupled" | "shared"`）。**
   `OperatorRouter` 将持续单调状态规则（`after_then`、`while_state`）路由至 `banks/bank_s_lora`，将原子动作、滑窗计数与截止时限规则（`now`、`count_in_window`、`b_without_a`、`a_not_followed`）路由至 `banks/bank_a_lora` + `DeterministicRingBuffer`（双门限迟滞脉冲 + $O(1)$ 物理时间戳滑窗队列，在 `t > t_onset + T` 精确清零过期事件，消除拖尾误报且无需多步文本解码）。传入 `routing="shared"` 可完全复现 v0.1 单 `text_lora` 行为。
3. **在线报警预算控制器（`OnlineAlarmController`，`alarm_budget_fa_per_h`）。**
   通过 $O(\log W)$ 因果滚动 Median/MAD 对数几率标准化（CPU 单步 `< 0.01 ms`）与自适应保形阈值更新，在镜头/光照漂移下将报警率约束在设定的每规则·小时预算内，并支持通过 `mon.feedback(rule_name, is_false_alarm=...)` 接入稀疏人工反馈。

## Glance-Stream-4B

同一套配方换到 Qwen3.5-4B 上，加载方式不变：

```python
gs = GlanceStream.from_pretrained("Vision-Decision/Glance-Stream-4B")     # Qwen3.5-4B（约 9 GB）+ 适配器
```

```bash
python examples/run_rules.py my_video.mp4 --model Vision-Decision/Glance-Stream-4B
```

![Glance-Stream-4B 在同一段厨房视频上：四条常驻规则、报警和框（真实模型输出）](assets/demo_4B.gif)

<sub>Glance-Stream-4B 在同一段 36 秒视频、同样四条规则上的真实输出，原始读出在 [`assets/demo_predictions_4B.json`](assets/demo_predictions_4B.json)，另有 [MP4](assets/demo_4B.mp4)。和 0.8B 的演示相比：11.5 秒刀已经放下时不再误报 "holding a knife"；框出现得多得多（77% 的读出 p(present) ≥ 0.5，0.8B 是 36%，而人物全程在画面里）。但它没看出 6.5 秒左右又切了一下，持刀报警晚了一秒（7.5 秒），这段切菜也没有报警。"hands washed" 规则跟着切菜段走，但概率一直在阈值附近（0.4–0.65）。本次运行的显存峰值 12.5 GB（RTX A6000，bf16，reference 引擎）。</sub>

| | 0.8B | 4B |
|---|---:|---:|
| 跨时间规则误报/规则·小时（召回 80%，EPIC-KITCHENS 22 条流，`routing="shared"`；同尺寸对照 → 规则训练后） | 289.9 → 173.4 | 162.8 → 93.3 |
| 框 Acc@0.5（HC-STVG v2，267 段） | **48.5** | 45.7 |
| "现在有没有 X" 规则的不遗忘检验（48 条流，`routing="shared"`，相对同尺寸对照） | 未能证明 | 通过 |

4B 在跨时间规则上的误报更少，0.8B 的人物框更准。**4B 事先登记的单适配器主检验没有通过**：在为它固定的 8 条流、6 名参与者上，误报从每规则·小时 152.8 次降到 76.5 次，但有 1 人反向，p = 0.0625，没有达到要求的 p ≤ 0.05。共同主检验（macro AUROC +0.073，p = 0.031）、22 条流上的误报下降（p = 0.004）和全部不遗忘检验都通过。细节见 [docs/EVALUATION.md](docs/EVALUATION.md#3-glance-stream-4b)。

## 工作方式

- **写入。** 每个帧组只写入一次模型状态。一个帧组是相邻两帧经 Qwen3.5 视觉塔的 2 帧 tubelet 得到的 64 个 token（256×256），每 0.5 秒另加一个文本时间戳。
- **记忆。** Gated-DeltaNet 层（每 4 层中的 3 层）的 `fp32` 递归状态贯穿整段视频。全注意力层只保留有界窗口：最近 4 秒的全部帧组，加上 600 秒以内每 2 秒一组，约 30k token。位置编码周期性平移回训练范围。
- **提问与语法路由。** 每条规则是从当前状态分叉出的短问题块，答完即丢弃，不写回状态。在 `routing="decoupled"` 下，`OperatorRouter` 将持续状态规则送入 `Bank-S`，将瞬时/滑窗/时限规则拆解为去重原子问题送入 `Bank-A` 并由 `DeterministicRingBuffer` 精确维护滑窗到期；在 `routing="shared"` 下，所有规则统一使用 `text_lora`。
- **答案。** 取第一个答案 token 上 yes/no 的概率，不生成文本。
- **框。** 框问题后接一个 latent token，在目标层读出它的隐状态，由读出头在最新帧的 64 个 patch 上给出框、IoU 置信度与存在概率。
- **零串扰适配器。** 视频写入始终走未改动的 Qwen3.5 基座，`Bank-S`、`Bank-A` 与 `box_lora` 仅作用于各自问题切片，互不干扰。

## 规则

| 类型 | 构造函数 | 何时算违反 | `routing="decoupled"` 路由通道 |
|---|---|---|---|
| `now` | `Rule.now(X)` | X 正在发生 | `Bank-A` |
| `after_then` | `Rule.after(A, forbidden=B)` | A 发生过之后又出现 B | `Bank-S` |
| `b_without_a` | `Rule.requires_before(B, A, within=T)` | B 开始前 T 秒内没有 A | `Bank-A` + `DeterministicRingBuffer` |
| `a_not_followed` | `Rule.must_follow(A, B, within=T)` | A 之后 T 秒内没有 B（从截止时刻起，到 B 出现为止） | `Bank-A` + 时限状态机 |
| `count_in_window` | `Rule.at_most(X, times=n, within=T)` | 最近 T 秒内 X 开始了超过 n 次 | `Bank-A` + `DeterministicRingBuffer` |
| `while_state` | `Rule.forbidden_between(A, C, B)` | 在 A 和下一个 C 之间出现 B | `Bank-S` |
| `custom` | `Rule.custom(text)` | 你自己写的是非问题 | `Bank-S` |

事件用简短现在时短语编写，例如 `"someone opens the fridge"`。每条规则还可设置 `name`、`threshold`（默认 0.5）、`k`（默认 2）、`cooldown_s`（默认 5 秒）和 `box`（人物描述）。实时视频源可以用 `mon.feed(frames, times, fps)` 喂帧；`violations()` 能根据带时间戳的事件算出规则违反真值区间。

## 安装

需要 Python ≥ 3.11、PyTorch ≥ 2.4、transformers ≥ 5.23（Qwen3.5）和 PyAV。`examples/make_demo.py` 还需要系统里有 `ffmpeg`。

```bash
git clone https://github.com/Vision-Decision/Glance-Stream && cd Glance-Stream && pip install -e ".[demo,test]"
python -m pytest tests                                      # 规则、语法路由、滑窗队列、在线报警控制器与回退单测
```

| 设备 | 引擎 | 精度 | 说明 |
|---|---|---|---|
| CUDA | `fast`（`auto` 默认启用） | 基座 bf16（或 W4A16/FP8），GDN 状态与 adapter fp32 | Triton 融合核 + CUDA Graph；安装 `flash-linear-attention` 可加速 GDN 块扫描 |
| CPU / MPS | `reference`（自动回退） | fp32 | macOS 与纯 CPU 开箱可跑，远达不到实时 |

## 结果

评测协议与 v0.2 说明见 [docs/EVALUATION.md](docs/EVALUATION.md)。

| 指标 | 数据 | 结果 |
|---|---|---|
| 跨时间规则的误报/规则·小时（事件召回 80%，`routing="shared"`） | EPIC-KITCHENS-100 的 22 条长流，来自 10 名参与者，均未参与训练 | 对照为同配方但不含规则训练：**289.9 → 173.4**（按参与者配对，p = 0.002） |
| 框 Acc@0.5（人物描述） | HC-STVG v2 测试集 267 段，2 fps | **48.5** |
| **4B**：跨时间规则的误报/规则·小时（事件召回 80%，`routing="shared"`；事先登记的主检验，**未通过**） | 22 条流中的 8 条，6 名参与者 | 相对 4B 对照 152.8 → 76.5（p = 0.0625，要求 p ≤ 0.05） |
| **4B**：同上，22 条流（次要分析） | 22 条流，10 名参与者 | 162.8 → 93.3（p = 0.004） |
| **4B**：框 Acc@0.5 | HC-STVG v2 测试集 267 段，2 fps | 45.7 |

## 已知局限

- **单适配器模式（`routing="shared"`）下的计数与时限规则。** 单一共享适配器直接回答所有规则时，`"T 秒内最多 N 次"` 倾向于多报，`"A 之后 T 秒内必须有 B"` 的排序能力未显著优于随机。默认开启的 `routing="decoupled"` 通过 `Bank-A` + `DeterministicRingBuffer` 解决滑窗精确到期清零问题。
- **0.8B 单适配器在简单规则上的非劣效检验未确立。** 在 48 条 10 分钟 `"现在有没有 X"` 流上，0.8B 单适配器的误报与对照持平，但未通过预设的 10% 非劣效界值（`routing="decoupled"` 会将 `now` 规则路由给独立的 `Bank-A` 原子适配器）。
- **4B：单适配器主检验没有通过**（6 名参与者上 p = 0.0625），框也不如 0.8B（45.7 vs 48.5）。
- **阈值与在线校准。** 固定 `threshold=0.5` 只是起点；跨场景部署可传入 `alarm_budget_fa_per_h=...` 启用 `OnlineAlarmController`，或在自有标注视频上用 `violations()` 标定阈值。
- **框只针对人。** 框头只在人物描述上训练和定量评测过（HC-STVG v2, 2 fps, 256×256）；给纯物体画框未测试。
- **领域与语言。** 训练数据是室内家居视频（Charades），评测是厨房场景。中文和自由措辞的规则在训练中出现过且可直接运行，但定量基准仅评测了英文模板措辞。

## 许可

- 代码：[Apache-2.0](LICENSE)。
- 权重：**CC BY-NC 4.0，仅限非商业用途**。训练数据包含仅限非商用和仅限研究用途的来源，见 [docs/DATA.md](docs/DATA.md)。
- 基座模型 Qwen/Qwen3.5-0.8B、Qwen/Qwen3.5-4B：Apache-2.0。
- 演示素材（两段演示相同）：Anna Shvets 的 [Woman Chopping Bell Pepper](https://www.pexels.com/video/woman-chopping-bell-pepper-6617422/)，遵循 [Pexels License](https://www.pexels.com/license/)。仓库只收录渲染后的演示视频，不含原片。
