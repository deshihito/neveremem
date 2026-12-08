# Chronoport A/B results (500 tok, PR #24 counter)

Protocol: episode repos (1 session = 1 episode entry, verbatim body) built
with the chronoport binary, `distill` (+ arm variant), then
`inject --profile agent --max-tokens 500`. Scored with
`eval/count_turn_presence.py` (coverage >= 0.6; ALL = all gold evidence
turns present, MEAN = per-question recall). LoCoMo facts:
neveremem-bench-local/facts.json (10,300 facts). MaxTok <= 500 held in
every arm (max observed 496).

Arms: base (no flags) / temporal (`distill --resolve-dates`) /
session (`inject --session-saturation`) / dual (`inject --dual-surprisal`)
/ combined (all three).

## LoCoMo (full: 5cat n=1,978, 4cat n=1,532) — measured 2026-12-08

| Arm | 4cat ALL | 4cat MEAN | 4cat ANS | 5cat ALL | C1 | C2 | C3 | C4 | C5 | AvgTok | MaxTok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.7781 | 0.8422 | 0.5928 | 0.8165 | 0.3511 | 0.8438 | 0.3933 | 0.9370 | 0.9484 | 486.3 | 496 |
| temporal | 0.7826 | 0.8473 | 0.5948 | 0.8190 | 0.3475 | 0.8531 | 0.3820 | 0.9441 | 0.9439 | 486.2 | 496 |
| session | 0.7624 | 0.8281 | 0.5805 | 0.7993 | 0.3546 | 0.8344 | 0.3933 | 0.9108 | 0.9260 | 484.0 | 496 |
| dual | 0.7748 | 0.8391 | 0.5934 | 0.8134 | 0.3475 | 0.8406 | 0.3708 | 0.9358 | 0.9462 | 485.2 | 496 |
| combined | 0.7500 | 0.8161 | 0.5774 | 0.7892 | 0.3227 | 0.8281 | 0.3596 | 0.9049 | 0.9238 | 483.4 | 496 |

Deltas vs base (4cat ALL): temporal **+0.45pt** (C2 +0.93pt, C4 +0.71pt;
C1 −0.36pt, C3 −1.13pt on n=89), session **−1.57pt** (C4 −2.62pt),
dual −0.33pt, combined −2.81pt.

Note on baselines: this is the plain distill->inject pipeline (no
--hybrid/--rerank), so base is NOT the PR #23 best-config local
reproduction (4cat ALL 0.847 with hybrid+rerank). The same base arm
under the run_500 coverage scorer reads 0.776 4cat TURN, consistent
with RESULTS-500.md. Deltas between arms are the A/B signal.

## LongMemEval-S (full 500) — measured 2026-12-09

Scored with eval/score_lme_streaming.py: the PR #24 counter's LME
definitions (gold = answer sessions; present via fact/card line mapping
or >= 0.6 coverage of any turn of the session), computed per item from
the per-item fact files because the combined LME facts.json is ~1 GB.
Headline = sessALL (all gold sessions present), sessMEAN = per-question
session recall. MaxTok <= 500 held in every arm (max observed 499).

| Arm | sessALL | sessMEAN | ANS | SSU | SSA | SSP | Multi | Temp | KU | AvgTok | MaxTok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.870 | 0.9252 | 0.5970 | 1.000 | 1.000 | 0.8333 | 0.7669 | 0.7970 | 0.9744 | 491.0 | 499 |
| temporal | 0.872 | 0.9259 | 0.5979 | 1.000 | 1.000 | 0.8333 | 0.7594 | 0.8120 | 0.9744 | 491.1 | 499 |
| session | 0.896 | 0.9407 | 0.6098 | 1.000 | 1.000 | 0.8667 | 0.8271 | 0.8195 | 0.9872 | 488.2 | 498 |
| dual | 0.870 | 0.9253 | 0.5980 | 1.000 | 1.000 | 0.8667 | 0.7669 | 0.8045 | 0.9487 | 491.2 | 498 |
| combined | 0.886 | 0.9352 | 0.6107 | 1.000 | 1.000 | 0.8667 | 0.7970 | 0.8195 | 0.9744 | 488.5 | 497 |

(n: SSU 70, SSA 56, SSP 30, Multi 133, Temp 133, KU 78.)

Deltas vs base (sessALL): temporal +0.2pt (Temp +1.50pt, Multi −0.75pt),
session **+2.6pt** (Multi +6.02pt, Temp +2.25pt, SSP +3.33pt, KU +1.28pt),
dual 0.0pt (KU −2.57pt offset by Temp/SSP), combined +1.6pt.

## Verdict per mechanism

- **(a) temporal (`--resolve-dates`)**: small, consistent gains on both
  benches, concentrated where designed (LoCoMo C2 +0.93pt, LME Temp
  +1.50pt), no material regression. Keep as opt-in; candidate for a
  later default-on discussion.
- **(b) session saturation (`--session-saturation`)**: the Chrono effect
  replicates on LME (+2.6pt sessALL, Multi +6.0pt) but **regresses
  LoCoMo −1.57pt 4cat ALL (C4 −2.62pt)** — beyond the 1pt guardrail.
  Trade-off is structural: LoCoMo evidence concentrates in few sessions
  (discount hurts), LME evidence spreads over many long sessions
  (discount helps). Kept opt-in, off by default, per the guardrail.
- **(c) dual surprisal (`--dual-surprisal`)**: neutral on both benches
  (LoCoMo −0.33pt, LME 0.0pt). No evidence it earns its complexity as
  implemented; kept opt-in for future tuning, not recommended.
- **combined**: LoCoMo −2.81pt / LME +1.6pt — dominated by (b)'s
  LoCoMo regression; not a default candidate.
- **(d) state-update tagging**: not implemented. (a)–(c) were benched
  first per plan; with (b)/(c) showing regression/neutral results, the
  next lever is retuning (b)'s discount shape for LoCoMo, not stacking
  a fourth mechanism. Recorded here as the explicit drop decision.
- **wavefront diffusion**: not ported (PPR already covers it), per plan.
