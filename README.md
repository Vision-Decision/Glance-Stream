# Glance-Stream

**Standing rules over a live video stream: one small model (0.8B, or 4B) checks all your yes/no rules together every
half second (16 per stream in our evaluation), including rules about what happened before, and boxes the person a rule
is about.**

[![Code license: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Weights license: CC BY-NC 4.0](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey.svg)](https://huggingface.co/Vision-Decision/Glance-Stream-0.8B)
[![Hugging Face: Glance-Stream-0.8B](https://img.shields.io/badge/%F0%9F%A4%97%20weights-Glance--Stream--0.8B-yellow.svg)](https://huggingface.co/Vision-Decision/Glance-Stream-0.8B)
[![Hugging Face: Glance-Stream-4B](https://img.shields.io/badge/%F0%9F%A4%97%20weights-Glance--Stream--4B-yellow.svg)](https://huggingface.co/Vision-Decision/Glance-Stream-4B)

[中文](README.zh-CN.md) · [Quick start](#quick-start) · [v0.2 features](#whats-new-in-v02) · [4B](#glance-stream-4b) · [Rules](#rules) · [Results](#results) ·
[Limitations](#limitations) · Hugging Face weights: [0.8B](https://huggingface.co/Vision-Decision/Glance-Stream-0.8B),
[4B](https://huggingface.co/Vision-Decision/Glance-Stream-4B) · [Changelog](CHANGELOG.md)

You attach rules to a 30 fps video: "is someone cutting vegetables right now", "whenever the fridge is opened it must be
closed within 30 seconds", "cutting is only allowed if hands were washed in the minute before". Every 0.5 s Glance-Stream
answers all of them at once, each as p(yes) for "is this rule violated right now", from one shared state of the stream.
An alert fires after two consecutive readouts above the rule's threshold (or under an online alarm-rate budget in v0.2).
A rule can also carry a person description; then you get that person's box in the current frame.

Instead of running one model call per rule, every rule is a short question forked from one shared state of the stream.
On 22 unseen EPIC-KITCHENS streams, training on cross-time rules cut false alarms on them from 289.9 to 173.4 per
rule-hour at the same target recall under a single shared adapter, and v0.2 adds syntax-routed `Bank-S` + `Bank-A`
adapters with exact sliding-window expiration, an online alarm-budget controller, and a single-pass fused CUDA/Triton
streaming engine. It is a non-commercial research prototype for indoor scenes, not an alert-free monitor.

![Glance-Stream-0.8B on a kitchen clip: four standing rules, their alerts and a box (real model outputs)](assets/demo.gif)

<sub>Glance-Stream-0.8B watching a 36 s kitchen clip at 30 fps with four rules (real model outputs, rendered by
[`examples/make_demo.py`](examples/make_demo.py); the raw readouts are in
[`assets/demo_predictions.json`](assets/demo_predictions.json)). Bars show p(yes) with the 0.5 threshold, the strips
show its history, red triangles are alerts. No hand-washing happens in the clip, so every cutting segment violates the
last rule. One alert is wrong: "holding a knife" fires at 11.5 s, just after the knife was put down. Footage: Anna Shvets / Pexels ([Pexels License](https://www.pexels.com/license/)). Also as [MP4](assets/demo.mp4).</sub>

## Quick start

```bash
pip install "glance-stream @ git+https://github.com/Vision-Decision/Glance-Stream"
# optional, CUDA only: fast Gated-DeltaNet kernels
pip install flash-linear-attention
```

```python
from glance_stream import GlanceStream, Rule

# engine="auto" uses the fast fused CUDA/Triton engine when available and falls back cleanly to "reference" on CPU/MPS.
# routing="decoupled" routes persistent state rules to Bank-S and atomic/window/deadline rules to Bank-A + ring buffer.
gs = GlanceStream.from_pretrained(
    "Vision-Decision/Glance-Stream-0.8B",
    engine="auto",                # "auto" | "fast" | "reference"
    routing="decoupled",          # "decoupled" (v0.2 multi-bank) | "shared" (v0.1 single adapter)
    alarm_budget_fa_per_h=None,   # set e.g. 6.0 to enable OnlineAlarmController adaptive thresholding
)
mon = gs.monitor([
    Rule.now("someone is cutting vegetables"),
    Rule.must_follow("someone opens the fridge", "someone closes the fridge", within=30),
    Rule.now("someone is holding a knife", box="the woman holding a knife"),
])
def on_readout(r):                                  # called every 0.5 s of video, as the stream is processed
    for name in r.alerts:
        print(f"{r.t:.1f}s ALERT {name} p={r.p[name]:.2f}", r.boxes.get(name))

readouts = mon.run("kitchen.mp4", fps=30, callback=on_readout)   # all readouts, also returned at the end
```

The first call downloads Qwen3.5-0.8B (about 1.7 GB) and the active Glance-Stream adapters and box head (about 140 MB).
Calling `GlanceStream("Vision-Decision/Glance-Stream-0.8B", ...)` directly is also supported as a shorthand for
`GlanceStream.from_pretrained(...)`.

On your own video, from the command line:

```bash
python examples/run_rules.py my_video.mp4                                     # the three rules above
python examples/run_rules.py my_video.mp4 --rules examples/kitchen_rules.json --out readouts.json
python examples/run_rules.py my_video.mp4 --engine fast --routing decoupled --alarm-budget 6.0
python examples/run_rules.py my_video.mp4 --rule "Is someone on the phone right now?"
python examples/make_demo.py my_video.mp4 readouts.json --out my_demo      # my_demo.mp4 / my_demo.gif
```

## What's new in v0.2

1. **Fast static/fused streaming engine (`engine="auto" | "fast" | "reference"`, [docs/ENGINE.md](docs/ENGINE.md)).**
   `StaticStream` replaces `fork()` KV copies with an addressed ring-KV slab + `fp32` Gated-DeltaNet recurrent state
   and fuses the frame write, multi-bank rule questions, and `BoxReadout` into a single CUDA-Graph-captured forward
   (`CarrierRoutes` + `FastVision`). Optional `delta_pruner=True` (`DeltaPruner` `{0, 16, 64}`), `quant="w4a16"` /
   `"fp8"` (`AsymmetricQuantLinear`, keeping GDN states in `fp32`), and `StaggeredStreamScheduler` enable real-time
   30 fps monitoring on a single GPU (~18–27 ms per frame step for 4B on A100 / RTX A6000; up to 8 concurrent 30 fps
   streams for 0.8B in `< 4 GB` VRAM). Off CUDA or without Triton, `engine="auto"` / `"fast"` falls back cleanly to
   `"reference"`.
2. **Syntax-routed multi-bank adapters (`routing="decoupled" | "shared"`).**
   `OperatorRouter` routes persistent monotone state rules (`after_then`, `while_state`) to `banks/bank_s_lora` and
   atomic/sliding-window/deadline rules (`now`, `count_in_window`, `b_without_a`, `a_not_followed`) to
   `banks/bank_a_lora` + `DeterministicRingBuffer` (an $O(1)$ physical-timestamp sliding-window impulse queue with
   Schmitt hysteresis that clears expired events immediately at `t > t_onset + T` without autoregressive count/time
   decoding). Pass `routing="shared"` to run the single v0.1 `text_lora.safetensors` adapter on all rules.
3. **Online alarm-budget controller (`OnlineAlarmController`, `alarm_budget_fa_per_h`).**
   Replaces uncalibrated fixed `0.5` thresholds under camera/lighting drift with causal rolling Median/MAD logit
   standardization ($O(\log W)$ per step, `< 0.01 ms` on CPU) and an adaptive conformal threshold parameterized by
   target alarms per rule-hour, plus optional sparse operator feedback via `mon.feedback(rule_name, is_false_alarm=...)`.

## Glance-Stream-4B

The same recipe on Qwen3.5-4B, loaded the same way:

```python
gs = GlanceStream.from_pretrained("Vision-Decision/Glance-Stream-4B")     # Qwen3.5-4B (~9 GB) + adapters
```

```bash
python examples/run_rules.py my_video.mp4 --model Vision-Decision/Glance-Stream-4B
```

![Glance-Stream-4B on the same kitchen clip: four standing rules, alerts and a box (real model outputs)](assets/demo_4B.gif)

<sub>Glance-Stream-4B on the same 36 s clip and rules as the demo above (real model outputs, raw readouts in
[`assets/demo_predictions_4B.json`](assets/demo_predictions_4B.json); also as [MP4](assets/demo_4B.mp4)). Against the
0.8B demo: no wrong "holding a knife" alert at 11.5 s after the knife is put down, and the box is shown far more often
(p(present) ≥ 0.5 at 77% of readouts, 36% for 0.8B; the woman is in view throughout). It misses that she resumes
cutting at about 6.5 s, so its knife alert comes a second late (7.5 s) and that cutting segment gets no alert. The
"hands washed" rule tracks the cutting segments but hovers near the threshold (0.4–0.65). Peak GPU memory for this
run: 12.5 GB (RTX A6000, bf16, reference engine).</sub>

| | 0.8B | 4B |
|---|---:|---:|
| Cross-time false alarms per rule-hour at 80% recall, 22 EPIC-KITCHENS streams (`routing="shared"`, baseline of the same size → rule-trained) | 289.9 → 173.4 | 162.8 → 93.3 |
| Box Acc@0.5, HC-STVG v2, 267 clips | **48.5** | 45.7 |
| "Now" rules, no-forgetting test against its baseline (48 streams, `routing="shared"`) | not established | met |

The 4B model raises fewer false alarms on cross-time rules; the 0.8B model boxes people better. **The pre-registered
primary 4B test (`routing="shared"`) was not met:** on the 8-stream, 6-participant set fixed for it, false alarms fell
from 152.8 to 76.5 per rule-hour, but one participant went the other way and p = 0.0625 (the test required p ≤ 0.05).
The co-primary ranking test (macro AUROC +0.073, p = 0.031), the 22-stream drop (p = 0.004) and all no-forgetting
checks pass. The two sizes were evaluated in separate runs with the same protocol but not on the same hardware, so read
the rows as levels, not a measured difference. Details in [docs/EVALUATION.md](docs/EVALUATION.md#3-glance-stream-4b).

## How it works

| Part | What it does |
|---|---|
| Stream | each frame group (two consecutive frames through the Qwen3.5 vision tower's 2-frame tubelet, 64 tokens at 256×256, plus a text timestamp every 0.5 s) is written once into the model's state |
| Memory | the Gated-DeltaNet layers (3 of every 4) carry their `fp32` recurrent state through the whole video; the full-attention layers keep a bounded window: every group of the last 4 s, older groups up to 600 s on a 2 s grid (about 30k tokens); positions are re-based so hour-long streams stay in the trained range |
| Rules & routing | every rule is a short question block forked from the current state, answered, and discarded: nothing is written back, so rules never affect each other or the stream. Under `routing="decoupled"`, `OperatorRouter` dispatches persistent state rules (`after_then`, `while_state`) to `Bank-S` and atomic/window/deadline rules (`now`, `count_in_window`, `b_without_a`, `a_not_followed`) to `Bank-A` + `DeterministicRingBuffer`; under `routing="shared"`, all rules use `text_lora` end-to-end |
| Answer | p(yes) from the first answer token, restricted to the yes/no tokens; no text is generated |
| Boxes | a latent token after the box question is read at the target layer; a choice over the newest frame's 64 patches, four ordinal edge distributions and an IoU head give the box, a presence head says whether the person is there |
| Adapters | LoRA adapters (`Bank-S`, `Bank-A`, or shared `rules`, plus `box`) act only on their own question slices; the video path runs the unchanged Qwen3.5 base model with zero cross-bank interference |

## Rules

| Type | Constructor | Violated when | Template / Bank (`routing="decoupled"`) |
|---|---|---|---|
| `now` | `Rule.now(X)` | X is happening | `Is this happening right now: X?` (`Bank-A`) |
| `after_then` | `Rule.after(A, forbidden=B)` | B happens after A has happened once | `Rule: after 'A' has happened, 'B' is not allowed. …` (`Bank-S`) |
| `b_without_a` | `Rule.requires_before(B, A, within=T)` | B starts with no A in the T s before | atomic `A`, `B` (`Bank-A` + `DeterministicRingBuffer`) |
| `a_not_followed` | `Rule.must_follow(A, B, within=T)` | A happened and no B within T s (from the deadline until B) | atomic `A`, `B` (`Bank-A` + deadline tracker) |
| `count_in_window` | `Rule.at_most(X, times=n, within=T)` | X started more than n times in the last T s | atomic `X` (`Bank-A` + `DeterministicRingBuffer`) |
| `while_state` | `Rule.forbidden_between(A, C, B)` | B happens between an A and the next C | `Rule: between 'A' and the next 'C', 'B' is not allowed. …` (`Bank-S`) |
| `custom` | `Rule.custom(text)` | your own yes/no question | your text (`Bank-S`) |

Every question gets `" Answer yes or no."` appended. Write events as short present-tense phrases
(`"someone opens the fridge"`). Each rule also takes `name`, `threshold` (default 0.5), `k` (consecutive readouts
before an alert, default 2), `cooldown_s` (default 5) and `box` (a person description, see below).

```python
from glance_stream import (
    GlanceStream, Rule, violations,
    OperatorRouter, DeterministicRingBuffer, OnlineAlarmController, DeltaPruner,
)

gs = GlanceStream.from_pretrained(
    "Vision-Decision/Glance-Stream-0.8B",
    engine="auto",
    routing="decoupled",
    alarm_budget_fa_per_h=8.0,
)
rules = [
    Rule.after("someone opens the fridge", "someone is cutting vegetables", name="no cutting after the fridge"),
    Rule.at_most("someone opens the fridge", times=3, within=120),
    Rule.forbidden_between("someone turns on the stove", "someone turns off the stove", "someone leaves the kitchen"),
    Rule.custom("Is a pan smoking?", threshold=0.7),
]
mon = gs.monitor(rules, every=0.5)
readouts = mon.run("kitchen.mp4", fps=30, start=60, end=180)
r = readouts[-1]
r.t, r.p, r.on, r.alerts          # time, score per rule, active flag per rule, rules alerting at this readout

# Optional sparse operator feedback when alarm_budget_fa_per_h is enabled:
mon.feedback("no cutting after the fridge", is_false_alarm=True)

# Live sources: feed decoded frames yourself, a torch uint8 tensor (T, 3, 256, 256) and their times (s) on a k/fps grid
mon.reset()
new_readouts = mon.feed(frames, times, fps=30)

# Ground truth for your own annotated video, to pick thresholds: violation intervals from timestamped events
violations(rules[0], [("someone opens the fridge", 3.0, 5.0), ("someone is cutting vegetables", 9.0, 20.0)], t_end=30)
# [[9.0, 20.0]]
```

**Boxes.** `Rule.now("someone is holding a knife", box="the woman holding a knife")` asks, at every readout, *Where is
the person described as "the woman holding a knife" right now?* and returns `r.boxes[name]` with normalised corners
`xyxy`, `presence` (P(the person is in the frame)) and `confidence` (predicted P(IoU ≥ 0.5)); `box.pixels(w, h)`
converts to pixels. The box head was trained on person descriptions; describe the person, not the object.

## Installation

Requires Python ≥ 3.11, PyTorch ≥ 2.4, transformers ≥ 5.23 (Qwen3.5) and PyAV.

```bash
pip install "glance-stream @ git+https://github.com/Vision-Decision/Glance-Stream"
# or from a clone
git clone https://github.com/Vision-Decision/Glance-Stream && cd Glance-Stream && pip install -e ".[demo,test]"
python -m pytest tests                                      # rules, router, ring buffer, alarm controller, CPU fallback
```

| Device | Engine | Precision | Notes |
|---|---|---|---|
| CUDA | `fast` (default via `auto`) | bf16 base (or W4A16/FP8), fp32 GDN state & adapters | Triton kernels + CUDA Graphs; install `flash-linear-attention` for fast GDN chunk kernels |
| CPU / MPS | `reference` (automatic fallback) | fp32 | works out of the box on macOS and Linux CPU, far from real time |

`examples/make_demo.py` also needs `ffmpeg` on PATH. Architecture details in [docs/ENGINE.md](docs/ENGINE.md).

## Results

Only final results are listed; protocols in [docs/EVALUATION.md](docs/EVALUATION.md).

| What | Data | Result |
|---|---|---|
| False alarms per rule-hour on cross-time rules, at 80% event recall (`routing="shared"`) | 22 EPIC-KITCHENS-100 streams from 10 participants, never trained on | **289.9 → 173.4** against the same recipe without rule training (p = 0.002 over participants) |
| Box Acc@0.5 (person descriptions) | HC-STVG v2 test, 267 clips, 2 fps | **48.5** |
| **4B**: false alarms per rule-hour on cross-time rules, at 80% event recall (`routing="shared"`, pre-registered primary, **not met**) | 8 of the 22 streams, 6 participants | 152.8 → 76.5 against the 4B baseline (p = 0.0625; required p ≤ 0.05) |
| **4B**: same, 22 streams (secondary) | 22 streams, 10 participants | 162.8 → 93.3 (p = 0.004) |
| **4B**: box Acc@0.5 | HC-STVG v2 test, 267 clips, 2 fps | 45.7 |

## Limitations

- **Shared-adapter count and deadline rules (`routing="shared"`).** When answering all rule types end-to-end with a
  single shared adapter, `"at most N times in T seconds"` rules over-count and `"A must be followed by B within T s"`
  was not significantly better than chance at ranking readouts. Use `routing="decoupled"` (the v0.2 default) so
  windowed counts and deadlines are tracked by `Bank-A` + `DeterministicRingBuffer` with exact physical-timestamp
  expiration.
- **0.8B shared adapter on simple rules.** Under `routing="shared"`, on a separate benchmark of `"is X happening now"`
  rules (48 ten-minute streams), the rule-trained 0.8B model's false alarms are on par with the baseline, but did not
  meet a pre-specified 10% non-inferiority margin (`routing="decoupled"` routes `"now"` rules to the dedicated
  `Bank-A` atomic adapter).
- **4B: the primary shared-adapter test was not met** (p = 0.0625 on 6 participants, see above), and its boxes are
  worse than 0.8B's (45.7 vs 48.5).
- **Thresholds and calibration.** Static `threshold=0.5` is a starting point; pass `alarm_budget_fa_per_h=...` to enable
  `OnlineAlarmController` under camera/domain shift, or tune thresholds per rule on your own annotated footage
  (`violations` computes the ground truth).
- **Boxes are for people**, trained and tested on person descriptions at 2 fps, read from a 256×256 frame. Object boxes
  are untested.
- **Domain.** Trained on indoor home clips (Charades), evaluated on kitchens. Only the English template wording was
  evaluated quantitatively; Chinese and free-form rules appeared in training but were not benchmarked.
- **Two sizes, 0.8B and 4B**, and yes/no + boxes outputs.

## Repository

| Path | What |
|---|---|
| `glance_stream/api.py` | `GlanceStream`, `Monitor`, `Readout`, `Box`, `resolve_engine` |
| `glance_stream/router.py` | `OperatorRouter`, `DeterministicRingBuffer`, `DebouncedImpulseTracker` (`Bank-S` + `Bank-A`) |
| `glance_stream/alarm_control.py` | `OnlineAlarmController`, `CausalLogitNormalizer`, `StreamMonitor` |
| `glance_stream/engine/` | fast CUDA/Triton engine (`StaticStream`, `CarrierRoutes`, `DeltaPruner`, `AsymmetricQuantLinear`, `StaggeredStreamScheduler`) |
| `glance_stream/rules.py` | rule types and wording, alert trigger, reference rule engine (`violations`) |
| `glance_stream/model/` | reference streaming engine (`stream.py`), split attention, slice-routed LoRA, box head |
| `glance_stream/video.py` | decoding at a fixed fps, tubelet pairs |
| `examples/` | `run_rules.py` (your video), `make_demo.py` (render), `kitchen_rules.json` |
| `docs/` | [EVALUATION.md](docs/EVALUATION.md), [ENGINE.md](docs/ENGINE.md), [DATA.md](docs/DATA.md) |

## License

- **Code**: [Apache-2.0](LICENSE).
- **Weights** ([Vision-Decision/Glance-Stream-0.8B](https://huggingface.co/Vision-Decision/Glance-Stream-0.8B),
  [Vision-Decision/Glance-Stream-4B](https://huggingface.co/Vision-Decision/Glance-Stream-4B)):
  **CC BY-NC 4.0, non-commercial use only.** The training data includes non-commercial and research-only sources; see
  [docs/DATA.md](docs/DATA.md).
- **Base models** [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and
  [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B): Apache-2.0, downloaded from their own repositories.
- **Demo footage** (both demos): [Woman Chopping Bell Pepper](https://www.pexels.com/video/woman-chopping-bell-pepper-6617422/) by
  Anna Shvets, [Pexels License](https://www.pexels.com/license/); only the rendered demo is included.

## Citation

```bibtex
@misc{glancestream2026,
  title  = {Glance-Stream: Standing Rules over a Live Video Stream},
  author = {Vision-Decision},
  year   = {2026},
  url    = {https://github.com/Vision-Decision/Glance-Stream},
  note   = {Glance-Stream-0.8B and Glance-Stream-4B, https://huggingface.co/Vision-Decision}
}
```

## Acknowledgements

- The [Qwen](https://huggingface.co/Qwen) team for Qwen3.5-0.8B and Qwen3.5-4B, and Hugging Face `transformers`.
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) for the Gated-DeltaNet kernels.
- The authors of Charades, Charades-STA, RepCount-A, HC-STVG and EPIC-KITCHENS-100.
- Anna Shvets for the demo footage.
