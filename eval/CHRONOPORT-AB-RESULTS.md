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

## LongMemEval-S (500) — pending re-run

First run was lost when the VM restarted and wiped /tmp before inject
outputs were scored (repos ~60% built, no results recorded). Re-run in
progress with the workdir on persistent storage; scored with
eval/score_lme_streaming.py (same counter definitions, memory-bounded).
