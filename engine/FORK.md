# Fork notes

Base: ChronoState by sahenjp (MIT License, see LICENSE and NOTICE).
Imported with full git history; the original repository is kept as the
`upstream` remote (https://github.com/sahenjp/chronostate.git).

## Purpose of this fork

Tight-budget retrieval on top of the ChronoState architecture:

- Primary target: 100-token budgets (micro tier, <=150 tokens).
- 250-token and above keep upstream behaviour unchanged.

The upstream project publishes measurements at 500 and 4,500 tokens
only; the 100/250-token range is unmeasured upstream and is the working
area of this fork.

## Planned first steps

1. Measure the unmodified base at 100 / 250 tokens (LoCoMo,
   LongMemEval-S) to establish the budget step-down curve.
2. Separate evidence selection from rendering in the packer, so the
   budget affects rendering only.
3. Clause-level micro-extracts and compact fixed-cost rendering
   (headers, state card) for the 100-token tier.

## Modifications

- Baseline measurements at 100/250 tokens (`BASELINE-100-250.md`),
  dynamic-budget experiment (`DYNAMIC-STOP-DEV200.md`), checkpointed
  benchmark runner and dev200 subset (`scripts/bench_checkpoint.py`,
  `scripts/bench_dynamic.py`, `subsets/dev200.json`). Engine untouched
  for those measurements.
- Micro tier for budgets <= 150 tokens (`MICRO-100TOK.md`): date-only
  session headers, colon-free speaker prefixes, lower excerpt
  floor/target under candidate pressure with a fuller excerpt guaranteed
  for the top-3 candidates, and stronger score-per-token selection.
  Budgets above 150 tokens keep upstream behaviour bit-for-bit
  (verified on dev200 at 250 tokens: 0 differing rows).
  Full 100-token results: LoCoMo TURN 0.669 -> 0.719,
  LongMemEval-S TURN 0.754 -> 0.806, zero budget overruns.
