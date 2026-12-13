# Micro tier（100tok 仕様）強化の実測記録

本家 ChronoState（sahenjp/chronostate @381e116）ベースライン
（`BASELINE-100-250.md`）に対する、予算 ≤150 tok 専用ティア
（micro tier）の追加強化。条件はベースラインと同一:
engine=chrono、tokenizer=o200k、LoCoMo は adversarial 込み、unit=turn。
250tok 以上はティア分岐（`MICRO_BUDGET_MAX=150`）により上流挙動のまま。

## 何が容量を食っていたか（実測）

- セッションヘッダ `[S1|3 Jan 24]` は 8–9 tok/セッション。100tok では
  選択セッション数（平均 2.7–3.8）× この固定費で予算の 1/4 前後を消費。
- 話者接頭辞 `Caroline: ` は本文込みで +1 tok/ターン（コロン分）。
- excerpt 下限・目標は候補数 ≥12 で 6 tok。平均選択ターンは
  LoCoMo 8.38 件 / LME 8.79 件（100tok）で、複数証拠カテゴリ
  （MH 平均 gold 3.12 件、Multi 2.46 件）が床になっていた。

## 実装した機構（micro tier のみ）

1. **日付のみヘッダ** `[20May23]`（約5 tok、セッション序数は落とす。
   日付は曖昧さのない日・月名・2桁年。日付不明時は `[S3]` に退避）。
2. **話者コロン除去** `Caroline …`（話者名自体は保持）。
3. **excerpt 床/目標の引き下げ + 上位保証**: 候補 ≥12 のとき
   目標 6→4 tok・下限 6→4 tok。ただし resonance 上位3候補は
   目標8・下限6 tok の厚い excerpt を保証する（答えが最もありそうな
   証拠の可読性を守り、裾で件数を稼ぐ配分）。
4. **score-per-token 強化**: coverage greedy のコスト指数
   RHO 0.30→0.50（micro のみ）。

試して**捨てた**もの（dev200 で無効〜悪化）: fill 指数引き上げ、
pass1 比率変更、session saturation 変更、近重複 dedup（発火ほぼ無し）、
excerpt atom のみで coverage を数える方式、候補上限変更、
excerpt 目標の引き上げ（7/8 tok は明確に悪化）。

## dev200 ablation（100tok TURN）

| 構成 | LoCoMo (n=200) | LME-S (n=199) |
|---|---:|---:|
| ベースライン（上流） | 0.665 | 0.789 |
| + 日付ヘッダのみ | 0.670 | 0.805 |
| + コロン除去のみ | 0.670 | 0.811 |
| + 両方（固定費圧縮） | 0.695 | 0.811 |
| + excerpt 床5 | 0.695 | 0.847 |
| + excerpt 床4（上位保証なし） | 0.715 | 0.853 |
| + 床4 + 上位3保証（出荷構成、RHO込み） | 0.705 | 0.847 |

## reader 側の簡易確認（答え文字列の包含率、dev200 LoCoMo）

excerpt を薄くすると TURN は上がるが文脈の可読性は下がる、を
答えの内容語がレンダリング文脈に含まれる割合で確認した:

| 構成 | 答え内容語の包含率 | 1語以上含む割合 |
|---|---:|---:|
| ベースライン | 0.234 | 0.477 |
| 床4（上位保証なし） | 0.183 | 0.381 |
| 床4 + 上位3保証（出荷） | 0.250 | 0.465 |

LME dev200 でも出荷構成は包含率 0.280（床4のみ 0.234）。
上位保証なしの床4は TURN 最大だが reader 指標が悪化するため不採用。
LLM reader による F1 実測は未実施（未確認事項）。

## 全量 100tok（出荷構成 vs ベースライン）

| Benchmark | 構成 | TURN | MEAN | SESSION | AvgTok | MaxTok | 超過 | 選択ターン平均 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LoCoMo (n=1,986) | ベースライン | 0.669 | 0.715 | 0.773 | 96.9 | 100 | 0 | 8.38 |
| LoCoMo | micro | **0.719** | **0.768** | **0.805** | 98.4 | 100 | 0 | 11.51 |
| LongMemEval-S (n=500) | ベースライン | 0.754 | 0.838 | 0.794 | 96.2 | 100 | 0 | 8.79 |
| LongMemEval-S | micro | **0.806** | **0.874** | **0.839** | 98.0 | 100 | 0 | 12.15 |

カテゴリ別 TURN:

| LoCoMo | MH | Temp | OD | SH | ADV |
|---|---:|---:|---:|---:|---:|
| ベースライン | 0.135 | 0.747 | 0.225 | 0.800 | 0.789 |
| micro | 0.178 | 0.775 | 0.281 | 0.856 | 0.850 |

| LME-S | SSU | SSA | SSP | Multi | Temp | KU |
|---|---:|---:|---:|---:|---:|---:|
| ベースライン | 0.969 | 1.000 | 0.633 | 0.464 | 0.765 | 0.903 |
| micro | 0.969 | 0.982 | 0.700 | 0.560 | 0.833 | 0.944 |

SSA のみ 1問分（56問中1問）低下。他は全カテゴリ改善。
誠実性: retrieved_turn_ids は実際にレンダリングされた excerpt の
ターンだけを数える（上流のまま）。トークン数は区切り込みで
o200k 正確計数し、全量で予算超過ゼロを確認。

## 250tok 回帰

dev200（LoCoMo 200問 / LME 199問）で再実行し、ベースライン全量結果の
同一質問行と突合: **retrieved_turn_ids / used_tokens とも差分 0 件**
（両ベンチ）。250tok は micro tier の分岐外で上流挙動と完全一致。
500tok は未再実行（分岐外であることはコード上自明なため）。

## 再現方法

```
PYTHONPATH=.deps:src python3 scripts/bench_checkpoint.py \
  --benchmark locomo --budget 100 --workers 2 --include-adversarial \
  --out-root results/micro100
PYTHONPATH=.deps:src python3 scripts/bench_checkpoint.py \
  --benchmark longmemeval_s --budget 100 --workers 1 \
  --include-adversarial --out-root results/micro100
PYTHONPATH=.deps:src python3 scripts/bench_sweep.py --configs base,final
```

注意: 索引ディスクキャッシュのキーはエンジンの git commit を含む。
コミット後はキャッシュが外れて索引再構築が走る（結果は同一）。
