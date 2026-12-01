# Primitive decoder from excitation-probe data: overnight experiments (2026-12-01)

Code: `agent/primitives/` (uncommitted, branch `albert/gainmodule`). Runs, logs, checkpoints:
`~/ckpts/primitives/<run>/{log.txt, metrics.json, model.pt}`; `*.out` there are stdouts.
Tables: `python ~/ckpts/primitives/collect.py` (forward), `collect_dec.py` (decoders).

## Setup

- Data: the 4 probe episodes, 107 clean trials + partial aborted ones, 19.7 min, 14 sessions = 14 anchors.
- Windows (`probe_dataset.py`, cached by `cache.py`): every 20 ms, 1 s raw history (pose, twist,
  wrench at ~490 Hz, real timestamps), the next 0.5 s of command (held target, K, D) and outcome
  (pose, env wrench, controller wrench) on a 10 ms grid; all in the TCP frame at now.
- **Split by session so the val anchors are unseen.** Two splits, each one free and one contact anchor:
  - A: val = ep3 session 1 (free, ~0.4 N) + ep4 session 1 (contact, ~12 N, had two force aborts); 43k train / 6.8k val windows
  - B: val = ep3 session 0 (free) + ep1 session 1 (hard contact, ~20 N preload); 42.5k / 7.3k
- Metric: error at the end of the 0.5 s window, absolute (mm, N) and as a ratio to persistence
  ("nothing changes": pose stays, wrench stays). Contact = mean |F| over the window > 3 N.
- Checkpoints are picked by val loss (mild selection bias on val; there is no third split with 14 anchors).

Two plant facts that matter for everything below:
- `filtered_force` in rawdata.h5 is env.py's 2.4 Hz low-pass (alpha 0.03); the controller acts on its
  own 30 Hz filter + 1.5 N deadband. The logged F lags what the controller used by ~20 ms (1.3 N rms).
  The physics models therefore carry the controller-side wrench W as the state and produce the logged F
  by passing W through env.py's filter.
- The arm is a near-ideal velocity source (1-8% of twist variance unexplained, ~4 ms) *except in hard
  contact*: at ep1 s1 (~20 N) 14-20% of the commanded linear velocity is not tracked. There the arm
  moves 0.85 mm rms per 0.5 s and even the oracle (law driven by the logged controller wrench) is off by
  1.1 mm, so split B's contact ratios are > 1 for every model and the absolute numbers are the ones to read.

## Ideas 1-2: forward model (history encoder; physics structure)

Absolute error at the window end on the val anchors (ratio to persistence in brackets):

| model | A contact pos mm / F N | A free pos mm / F N | B contact pos mm / F N | B free pos mm / F N |
|---|---|---|---|---|
| persistence | 5.07 / 9.87 | 5.78 / 0.79 | 0.85 / 2.74 | 5.81 / 0.27 |
| law + logged wrench (oracle, F not predicted) | 0.23 / - | 0.13 / - | 1.13 / - | 0.10 / - |
| law + frozen wrench | 4.44 / 9.56 | 0.42 / 0.89 | 1.75 / 2.58 | 0.10 / 0.78 |
| direct transformer, no history | 4.45 / 8.82 | 2.79 / 2.04 | 1.72 / 4.25 | 2.23 / 2.27 |
| direct, kernel history | 4.76 / 9.47 | 2.90 / 2.54 | 1.45 / 3.12 | 3.59 / 1.24 |
| direct, GRU history | 4.54 / 9.02 | 3.32 / 1.83 | 1.38 / 2.94 | 3.57 / 0.97 |
| physics (law + learned wrench GRU), no history | 3.82 / 8.49 | 1.20 / 2.84 | 1.49 / 2.55 | 0.71 / 2.32 |
| physics, kernel history | 3.76 / 8.48 | 1.29 / 3.01 | 1.50 / 2.56 | 0.80 / 2.48 |
| physics, GRU history | 3.76 / 8.47 | 1.33 / 2.99 | 1.51 / 2.44 | 0.81 / 2.49 |
| law + unilateral wall on the contact normal (no learning, k 2000 N/m) | 3.80 / 8.48 | 0.42 / 0.89 | 1.63 / 2.32 | 0.10 / 0.78 |
| **wall + learned wrench, gated on contact** | **3.67 / 8.28** | **0.44 / 0.92** | **1.42 / 2.21** | **0.10 / 0.79** |

Val loss (normalized MSE on pose + env wrench + controller wrench): frozen 1.415 / 0.136 (A / B),
wall 1.334 / 0.129, physics 1.25 / 0.129, **gated wall + learned 1.227 / 0.112**.

Findings:
1. **The motion is solved; the wrench is the problem, and it does not transfer across anchors.**
   Given the wrench, the law predicts motion to 0.1-0.2 mm. Predicting the wrench at an unseen anchor
   beats freezing it by only 10-20% with anything tried.
2. **Every learned model is best after its first epoch, then memorizes the 12 training anchors**
   (train loss keeps falling, val rises from epoch 1). The direct transformers are worse than the
   frozen wrench everywhere on unseen anchors. This is a data limit (anchor diversity), not a model
   limit; more epochs, bigger models or a better history encoder will not fix it.
3. **History encoder: no measurable effect** (none ≈ kernel ≈ GRU in every column). With this data
   the windows' own history does not tell the model how the next 0.5 s of contact will go. Two
   parameter-free attempts to use it also failed: a recency-weighted local linear stiffness fit on
   the window's own history is *worse* than frozen at every setting (val 3.7-12.5 on A); contact here
   is unilateral, slips, and the 2.4 Hz logged force lags.
4. **The learned-only models invent wrench in free space** (2.8 N vs 0.9 N on A): training is ~60%
   contact. A unilateral wall along the current force direction (free across it and in rotation)
   matches the learned models in contact with zero parameters and cannot hallucinate in free space;
   gating a learned residual on contact keeps both properties and is the best model on both splits.
   Best wall stiffness ~2000 N/m (cable/plug compliance), insensitive to the contact threshold.

**More anchors help, not saturated at 12** (gated model, best val loss; two random subsets each):

| train anchors | 3 | 6 | 9 | 12 |
|---|---|---|---|---|
| split A | 1.32 / 1.30 | 1.24 / 1.31 | 1.23 / 1.23 | 1.22 |
| split B | 0.128 / 0.128 | 0.118 / 0.129 | 0.119 / 0.111 | 0.112 |

(wall alone 1.334 / 0.129, frozen 1.415 / 0.136.) A session of 8 trials is ~1.5 min of robot time:
30 more anchors is about an hour on the arm, and the most direct lever on the forward model.

## Ideas 3-5: primitive decoder through the forward model

`PrimitiveModel`: code = VQ(encoder(context, 0.5 s outcome)); decoder(context, code) -> target path
(10 knots, piecewise linear from the target now), one K and damping ratio per axis for the chunk
(squashed into the probes' K range, D = 2 zeta sqrt(M K)). Trained 15 epochs through a *frozen*
forward model. Forward model for these runs: the wall (no learned parameters, so the decoder cannot
exploit a learned model's errors; its geometry sensitivity is physically meaningful: series springs
along the contact normal, nothing across it). Two runs repeat through the gated learned model (`A_pw_*`).

Columns: outcome error at the window end when the decoded command is rolled through the forward model
(the logged command through the same model in brackets = the floor); codes used / perplexity; wrench
change per mm of geometry error in contact (decoded vs logged); median decoded linear K; contact
stiffness across / along the normal; fraction of decoded linear K under the 300 N/m floor.

```
run                    | outcome err, decoded cmd (logged cmd)          | codes      | geo dF N/mm   | K lin median (N/m)     | contact K_t/K_n | K<floor lin
                       | contact pos mm   F N  | free pos mm   F N   | used perpl | dec   (log)   | decoded                | dec  (log)      | dec
A_pw_dec2_con          |  4.7 (3.7)  8.7 (8.3) |  3.6 (0.4) 0.89 |  63  52.7 | 0.145 (0.151) |   531   583   482        | 1.02 (1.00)    | 0.07 0.03 0.01
A_pw_dec3_stab1000     |  5.1 (3.7)  8.5 (8.3) |  4.1 (0.4) 0.89 |  64  51.6 | 0.080 (0.144) |   311   314   349        | 1.03 (1.00)    | 0.41 0.43 0.30
Aw_dec1_rec            |  8.5 (3.8)  9.0 (8.5) |  7.6 (0.4) 0.89 |   7   4.3 | 0.086 (0.057) |   485   534   558        | 0.92 (1.00)    | 0.03 0.00 0.01
Aw_dec2_con            |  4.7 (3.8)  8.7 (8.5) |  4.2 (0.4) 0.89 |  64  53.7 | 0.062 (0.054) |   543   581   452        | 1.11 (1.00)    | 0.04 0.02 0.01
Aw_dec3_stab1000       |  4.7 (3.8)  8.5 (8.5) |  4.4 (0.4) 0.89 |  64  49.0 | 0.030 (0.050) |   305   344   296        | 1.10 (1.00)    | 0.46 0.30 0.54
Aw_dec4_stab300        |  4.7 (3.8)  8.7 (8.5) |  3.8 (0.4) 0.89 |  64  54.5 | 0.037 (0.056) |   387   394   360        | 1.11 (1.00)    | 0.07 0.12 0.16
Aw_dec4_stab3000       |  5.1 (3.8)  8.6 (8.5) |  4.4 (0.4) 0.89 |  64  54.8 | 0.025 (0.052) |   299   309   271        | 1.14 (1.00)    | 0.50 0.43 0.68
Aw_dec5_codes16        |  4.7 (3.8)  8.5 (8.5) |  4.2 (0.4) 0.89 |  16  14.7 | 0.030 (0.055) |   303   341   297        | 1.10 (1.00)    | 0.46 0.30 0.53
Aw_dec5_codes256       |  4.6 (3.8)  8.5 (8.5) |  4.1 (0.4) 0.89 | 241 131.9 | 0.028 (0.052) |   306   369   301        | 1.09 (1.00)    | 0.44 0.26 0.49
Aw_dec6_dist0.1        |  4.8 (3.8)  8.5 (8.5) |  4.2 (0.4) 0.89 |  64  51.3 | 0.027 (0.053) |   275   336   261        | 1.19 (1.00)    | 0.68 0.37 0.71
Aw_dec6_dist1          |  4.8 (3.8)  8.6 (8.5) |  4.3 (0.4) 0.89 |  64  54.4 | 0.026 (0.053) |   326   360   299        | 1.10 (1.00)    | 0.38 0.28 0.51
Aw_dec7_invlaw_con     |  4.6 (3.8)  8.7 (8.5) |  3.8 (0.4) 0.89 |  63  49.9 | 0.075 (0.054) |   371   543   477        | 1.06 (1.00)    | 0.29 0.03 0.06
Aw_dec7_invlaw_full    |  4.5 (3.8)  8.7 (8.5) |  4.1 (0.4) 0.89 |  64  55.7 | 0.026 (0.055) |   274   347   235        | 1.18 (1.00)    | 0.69 0.07 0.79
Bw_dec3_stab1000       |  2.3 (1.6)  3.6 (2.3) |  3.7 (0.1) 0.78 |  55  39.7 | 0.051 (0.109) |   320   338   296        | 1.13 (1.00)    | 0.42 0.37 0.51
Bw_dec6_dist0.1        |  2.5 (1.6)  4.2 (2.3) |  3.6 (0.1) 0.78 |  57  41.3 | 0.040 (0.109) |   300   330   259        | 1.31 (1.00)    | 0.50 0.43 0.68
Bw_dec7_invlaw_full    |  1.1 (1.6)  2.6 (2.3) |  3.5 (0.1) 0.78 |  60  42.3 | 0.049 (0.110) |   278   349   239        | 1.26 (1.00)    | 0.60 0.24 0.75
```

Pose drift under a constant 3 N / 0.3 Nm external wrench, mm per N at the window end (decoded vs logged):
dec6_dist0.1 0.29 / 0.61 (A contact), dec6_dist1 0.25 / 0.61, invlaw_full 0.28 / 0.60; B similar.
Decoded damping ratio (median, linear): logged 2.0; con 3.6; stab1000 11.0; dist1 12.0; invlaw_full 11.2
(the range caps at 12). D/K: logged 0.8 s; con 1.2 s; stability runs 4.5-5 s.

Findings:
5. **Outcome consistency is the objective that works; reconstruction alone does not.** Reconstructing
   the logged random-multisine commands collapses to 7 codes and misses the outcome by 8.5 mm (contact) /
   7.6 mm (free). Training through the forward model uses all codes (perplexity ~50) and gets within
   ~1 mm of the logged command's own error in contact (4.7 vs 3.8 mm A; through the gated learned model
   4.7 vs 3.7). Decoded commands are a *different* command with the same outcome, as intended.
6. **Free-space outcome error stays ~4 mm (logged command: 0.4 mm), whatever the codebook size or
   parameterization.** 16, 64 and 256 codes all give 4.1-4.4 mm; the train split shows 2 mm, so part
   of it is the unseen anchor. My best explanation is rate-distortion: the probe motions are random
   multisines (a ~300-dimensional chunk space), and quantization error in that many dimensions shrinks
   very slowly with codebook size, so a vocabulary *cannot* cover random excitation. Not tested
   properly: the continuous-latent check I ran used a VQ-trained decoder. Next run to settle it:
   `--n_codes 0`. If it is quantization, it argues for code + continuous parameters (e.g. direction /
   distance / gains as continuous arguments of a discrete intent), not a bigger codebook.
7. **The stability terms are gamed through the horizon.** Geometry stability (series springs along
   the normal) halves the wrench sensitivity to a 2 mm geometry error (0.025-0.03 vs 0.05 N/mm) and the
   disturbance term halves pose drift under a 3 N push (0.25-0.29 vs 0.6 mm/N), both at almost no
   outcome cost. But the decoder does it by maxing out damping (zeta ~11-12, D/K ~5 s against the 0.5 s
   window): nothing has time to respond, so both tests pass. That is sluggishness, not stability, and
   it is also why anisotropy barely appears (across/along the normal 1.10-1.31 vs 1.00 for the logged
   gains; strongest with the disturbance term on split B, 225 vs 167 N/m). The 300 N/m floor alone just
   pins every axis to the floor.
8. **Inverse-law parameterization** (decoder outputs the desired path; target = path + (D v - F) / K)
   is the best on contact outcomes on both splits (A 4.5 mm; B 1.1 mm, *better* than the logged command
   through the same model, 1.6 mm) and costs nothing; it does not fix finding 6.

## What I would do next

1. **Measure stability at steady state, not at the end of a 0.5 s rollout.** For a constant
   perturbation the static answers are closed form from the law and the wall: geometry error delta gives
   dF = (K k_wall / (K + k_wall)) delta along the normal and 0 across it; a disturbance f gives
   dx = f / K across the normal and ~0 along it (the wall carries it). Penalize those two plus a
   settling-time / tracking term (or cap zeta near 1-2). Then the trade-off you described is explicit:
   compliant along the contact normal (geometry), stiff across it (cable tension, gravity), and the
   decoder cannot buy either with damping. I expect the anisotropy to appear there.
2. **More anchors.** The forward model is anchor-limited (finding 2 and the scaling table); about an
   hour of probe sessions at new anchors, with the drift mode on, is the cheapest improvement available.
   The drift mode also gives the transport data none of these windows contain (offsets <= 2 cm).
3. **Discrete intent + continuous arguments** instead of a flat codebook, once `--n_codes 0` confirms
   finding 6.
4. Keep the gated wall + learned forward model and the inverse-law decoder; drop the direct
   transformer and the history encoders for now (no measurable benefit on this data; revisit with more
   anchors).

## Caveats

- 14 anchors, val = 2 anchors per split; differences of a few percent between models are within noise.
- Checkpoints are selected on val loss.
- Decoder metrics are measured *through* the forward model (the wall for most runs). Real outcomes of
  decoded commands are untested; the next check is to play a few decoded primitives on the arm.
- Window contact label: mean |F| > 3 N; the wall switches on above 6 N.
- Nothing was run on the robot. Drift mode in excitation_probe.py is tested offline only.
