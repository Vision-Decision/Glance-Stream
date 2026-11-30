# Evaluation

This page lists every number the README and the model cards report, how each was measured, and what was not
measured. Sections 1–2 cover Glance-Stream-0.8B (v0.1 shared rule adapter + box head), section 3 covers Glance-Stream-4B,
and section 4 covers the v0.2 additions (syntax-routed multi-bank adapters, online alarm-budget control, and the fast
streaming engine).

## 1. Cross-time rule false alarms (EPIC-KITCHENS-100, 22 streams, shared adapter)

| | baseline (same recipe without rule training) | Glance-Stream-0.8B (`routing="shared"`) |
|---|---:|---:|
| false alarms per rule-hour on cross-time rules, at 80% event recall | 289.9 | **173.4** |

- **Streams.** 22 native EPIC-KITCHENS-100 videos from 10 participants, streamed whole at 30 fps. None of these videos
  or participants is in the training data (training used Charades clips only).
- **Rules.** Generated per stream by the rule engine in `glance_stream/rules.py` from the human action annotations
  ("verb noun" segments): the five cross-time types (`after_then`, `b_without_a`, `a_not_followed`,
  `count_in_window`, `while_state`) plus `now` rules. Ground truth is the violation intervals the rule engine computes;
  no model or language model produces a label. Questions use the fixed templates (`Rule.template()`).
- **Readout.** 600 s memory window (all frame groups of the last 4 s, older groups up to 600 s on a 2 s grid, recurrent state
  over the whole video), every rule asked every 0.5 s, p(yes) from the first answer token, reference engine.
- **Alerts and scoring.** An alert fires after 2 consecutive readouts at or above the threshold, then a 5 s cooldown.
  A violation interval is hit if an alert falls inside it (with tolerance; none before the deadline for
  `a_not_followed`); further alerts in the same interval are duplicates; every other alert is a false alarm. The
  threshold is chosen for 80% event recall on the other participants (leave one participant out) and applied to the
  held-out participant. False alarms are counted on rules that are violated at least once and divided by their total
  rule time.
- **Comparison.** The baseline is trained with the same recipe, steps and data order but without the cross-time rule
  batches. The difference is significant over participants (paired exact sign-flip test, p = 0.002, the smallest
  attainable with 10 participants).
- **What it does not say.** Under a single shared adapter (`routing="shared"`), this is a false-alarm number pooled over
  the five cross-time types; per type, `a_not_followed` rules are not significantly better than chance at ranking
  readouts, and `count_in_window` rules fire too often because smooth recurrent states latch rather than expiring sharp
  sliding-window counts (addressed in v0.2 by `routing="decoupled"`, see section 4).

## 2. Boxes (HC-STVG v2 test, 267 clips)

| | Glance-Stream-0.8B |
|---|---:|
| Acc@0.5 (box IoU ≥ 0.5 with the annotated person, readouts inside the annotated tube) | **48.5** |

- **Weights.** The released box adapter and head (1,500 training steps; the earlier 600-step version reached 43.7 on the same clips).
- **Clips.** 267 HC-STVG v2 test clips (a fixed list; the first 300 after a seeded shuffle, minus 33 clips whose video
  could not be obtained). Each clip is streamed at 2 fps, 256×256, with a 4–60 s window; one box readout per second.
- **Question.** `Where is the person described as "<HC-STVG caption>" right now? Answer with a box.` The box head
  reads the newest frame group. Acc@0.5 is over the readouts that fall inside the annotated time span (1,960
  readouts), not gated by the presence probability.
- **Scope.** HC-STVG describes people, so the head was trained and tested on person descriptions only. Objects ("the
  knife") are untested.

## 3. Glance-Stream-4B

The same recipe on Qwen3.5-4B, with only the model size changed. Every 4B comparison is against **the 4B baseline**
(the same recipe on Qwen3.5-4B without the cross-time rule batches, shipped in v0.2 as `banks/bank_a_lora`), with both
arms evaluated on the same hardware. The tests and their thresholds were written down before any 4B result existed.
Differences are means over participants with an exact paired sign-flip test (the smallest attainable p is 0.031 with 6
participants and 0.002 with 10).

| | 4B baseline | Glance-Stream-4B (`routing="shared"`) | difference (p) | pre-registered test |
|---|---:|---:|---|---|
| cross-time false alarms per rule-hour at 80% event recall, 8 streams / 6 participants | 152.8 | 76.5 | −74, 5 of 6 lower (p = 0.0625) | primary: lower with p ≤ 0.05, **not met** |
| cross-time macro AUROC over the five types, same 8 streams | 0.701 | 0.793 | +0.073 (p = 0.031) | co-primary: ≥ +0.05 with p ≤ 0.05, met |
| cross-time false alarms per rule-hour at 80% event recall, 22 streams / 10 participants | 162.8 | 93.3 | −72, 9 of 10 lower (p = 0.004) | secondary |
| cross-time macro AUROC, 22 streams | 0.687 | 0.793 | +0.106 (p = 0.002) | secondary |
| "now" rule false alarms per rule-hour, 48 deployment streams | 42.6 | 37.3 | ratio 0.876 [0.771, 0.998] | no forgetting: upper bound ≤ 1.10, met |
| event presence AUROC / Charades-STA mIoU, short clips at 2 fps | 0.908 / 62.4 | 0.905 / 61.6 | −0.002 / −0.9 | no forgetting: drops ≤ 0.01 / ≤ 2, met |
| box Acc@0.5, HC-STVG v2 test, 267 clips | — | **45.7** | | |

- **Primary not met.** The 8-stream set is the original EPIC-KITCHENS-100 subset (6 participants) on which the 4B
  primary test was fixed. False alarms halved, but one participant went up (+12.6), so the exact test stops at
  p = 0.0625. The 22-stream set is the 0.8B main set (section 1); for 4B it is a secondary analysis.
- **Per type** (22 streams, AUROC, baseline → 4B `routing="shared"`): `after_then` 0.880 → 0.924, `b_without_a` 0.721 → 0.886,
  `while_state` 0.852 → 0.941, `count_in_window` 0.709 → 0.767, `a_not_followed` 0.465 → 0.629. On counting questions
  with true counts of 1–7 the mean signed error moves from −0.24 (baseline) to +0.96 under the shared rule adapter.

## 4. v0.2: Syntax-routed banks, online alarm control, and fast engine

- **Syntax-routed multi-bank mode (`routing="decoupled"`).** Separates persistent state rules (`after_then`, `while_state`
  → `banks/bank_s_lora`) from atomic/sliding-window/deadline rules (`now`, `count_in_window`, `b_without_a`,
  `a_not_followed` → `banks/bank_a_lora` + `DeterministicRingBuffer`). On 0.8B, `banks/bank_s_lora` was trained on the
  600 s hierarchical window with explicit post-clearance `[e0, e0 + 15 s]` negatives and reversed-order counterfactual
  splices (seeds 42/43/44 provided), while `banks/bank_a_lora` (`ba_clean`, plus `banks/bank_a_full_lora`) was trained
  exclusively on onset-aligned atomic perception without cross-time latching dilution. `DeterministicRingBuffer` evicts
  expired onsets at `t > t_onset + T` in $O(1)$ time (`~0.002 ms/step`), eliminating post-window tail stickiness.
- **Online alarm-budget controller (`OnlineAlarmController`).** Standardises per-rule logits causally with a rolling
  Median/MAD window ($O(\log W)$ per readout, `< 0.01 ms` on CPU) and updates an adaptive conformal threshold to bound
  realised alarms per rule-hour (`alarm_budget_fa_per_h`), with optional sparse human feedback (`Monitor.feedback`).
- **Fast streaming engine (`engine="fast"`).** Verified for decision and box equivalence against the reference engine:
  on 30 fps streams with 16 rules and 1 box, 4B fused steps achieve `< 1%` false-alarm-rate drift under W4A16 /
  `DeltaPruner {0, 16, 64}` on spliced Charades streams (`99.1%` alarm agreement) and `-0.05 pp` box `Acc@0.5` delta on
  0.8B, while reaching real-time 30 fps (`~18–27 ms` mean frame step for 4B on A100 / RTX A6000; 8 concurrent 30 fps
  streams for 0.8B in `< 4 GB` VRAM).

## Composite check (release weights)

On one 36 s kitchen clip at 30 fps with four rules and one box (reference engine; for 0.8B on an A100, for 4B on an RTX
A6000): the rule probabilities of the released model are bit-identical to those of the rule-training checkpoint alone,
and its boxes are bit-identical to those of the box checkpoint alone (`checks/independence.json`). Under v0.2
slice-routed multi-bank execution (`heads.routed_lora` and `StaticStream`), `Bank-S`, `Bank-A`, `box_lora`, and the base
video path likewise have zero cross-interference (tested in `tests/test_v2_engine_router_alarm.py`).

## Scope notes and unmeasured settings

- **Chinese and free-form phrasings.** Training rules included both English and Chinese phrasings, and the Qwen3.5
  backbone natively tokenises Chinese, so `Rule.custom(...)` or Chinese event phrases run out of the box; however, all
  quantitative benchmarks above used the English `Rule.template()` phrasings only.
- **Boxes at 30 fps and object boxes.** The fast and reference engines execute `BoxReadout` at 30 fps (0.5 s readout
  cadence, as in the 30 fps kitchen demos), whereas the quantitative `Acc@0.5` numbers (`48.5` for 0.8B, `45.7` for 4B)
  were measured under the standard 2 fps HC-STVG v2 person-grounding protocol. Object-only descriptions remain untested.
