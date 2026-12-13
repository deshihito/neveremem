# ChronoState ベースライン実測（100 / 250 / 500 tok）

本家 ChronoState（sahenjp/chronostate @381e116、fork commit ff5b1b2）の未実測域
100/250tok を実測し、500tok 公開値と並べるための記録。
条件は全予算で統一: engine=chrono、tokenizer=o200k（tiktoken o200k_base）、
LoCoMo はカテゴリ1-5込み（--include-adversarial）、unit=turn。
TURN = strict all-evidence recall、MEAN = mean evidence-turn recall、
SESSION = strict all-evidence session recall（いずれも gold 空の質問を除く平均）。

## 500tok sanity check（公式 runner、公開値との照合）

実行: `memsearch.eval.runner --engine chrono --benchmark all --any-budget 500
--include-adversarial --tokenizer o200k --workers 2`、所要 2,531 秒（このVMでの実測）。
結果 JSON: `results/chrono_all_turn_500tok_20261209-115734.json`

| Benchmark | 指標 | 実測 | 公開値 (README) | 差 |
|---|---|---:|---:|---:|
| LoCoMo (n=1,986、gold有 1,977) | TURN | 0.8483 | 0.848 | +0.000 |
| | MEAN | 0.8943 | 0.894 | +0.000 |
| | SESSION | 0.9095 | 0.909 | +0.001 |
| LongMemEval-S (n=500、gold有 479) | TURN | 0.9415 | 0.942 | −0.001 |
| | MEAN | 0.9644 | 0.964 | +0.000 |
| | SESSION | 0.9600 | 0.960 | ±0.000 |

カテゴリ別 TURN も公開値と一致（LoCoMo MH 0.413 / Temp 0.875 / OD 0.494 /
SH 0.967 / ADV 0.951、LME SSU 0.984 / SSA 1.000 / SSP 0.833 / Multi 0.880 /
Temp 0.947 / KU 1.000）。AvgTok は LoCoMo 497.1 / LME 496.9、MaxTok は
両ベンチとも 500 で**予算超過ゼロ**。→ 測定系は公開値と同一条件で再現できている。

## 全体結果（overall）

250/100 は後述のチェックポイント runner で全量実測。AvgTok/MaxTok は全質問の平均/最大、
超過は used_tokens が予算を超えた質問数。

| Benchmark | 予算 | TURN | MEAN | SESSION | AvgTok | MaxTok | 超過 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoCoMo | 500 | 0.848 | 0.894 | 0.910 | 497.1 | 500 | 0 |
| LoCoMo | 250 | 0.783 | 0.834 | 0.861 | 247.1 | 250 | 0 |
| LoCoMo | 100 | 0.669 | 0.715 | 0.773 | 96.9 | 100 | 0 |
| LongMemEval-S | 500 | 0.942 | 0.964 | 0.960 | 496.9 | 500 | 0 |
| LongMemEval-S | 250 | 0.875 | 0.931 | 0.902 | 246.9 | 250 | 0 |
| LongMemEval-S | 100 | 0.754 | 0.838 | 0.794 | 96.2 | 100 | 0 |

結果ファイル: 500 は上記公式 JSON、250/100 は
`results/checkpoints/ckpt_locomo_{250,100}tok.json` /
`results/checkpoints/ckpt_longmemeval_s_{250,100}tok.json`
（質問単位の生行は `results/checkpoints/<bench>_<budget>tok/q_*.json`）。

## カテゴリ別 TURN

LoCoMo（n: MH 282 / Temp 321 / OD 96 / SH 841 / ADV 446）

| 予算 | MH | Temp | OD | SH | ADV |
|---:|---:|---:|---:|---:|---:|
| 500 | 0.413 | 0.875 | 0.494 | 0.967 | 0.951 |
| 250 | 0.278 | 0.831 | 0.404 | 0.906 | 0.910 |
| 100 | 0.135 | 0.747 | 0.225 | 0.800 | 0.789 |

LongMemEval-S（n: SSU 70 / SSA 56 / SSP 30 / Multi 133 / Temp 133 / KU 78）

| 予算 | SSU | SSA | SSP | Multi | Temp | KU |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.984 | 1.000 | 0.833 | 0.880 | 0.947 | 1.000 |
| 250 | 0.984 | 1.000 | 0.733 | 0.728 | 0.886 | 0.972 |
| 100 | 0.969 | 1.000 | 0.633 | 0.464 | 0.765 | 0.903 |

## 劣化カーブの所見（100 → 250 → 500）

- **両ベンチとも 250→100 の段差が 500→250 より大きい。** TURN の落差は
  LoCoMo −6.5pt（500→250）→ −11.4pt（250→100）、LME −6.7pt → −12.1pt。
  劣化は 250 以下で加速する。
- **複数証拠カテゴリが崩れる。** 最大の落差は LME Multi（0.880→0.728→0.464、
  累計 −41.6pt）と LoCoMo MH（0.413→0.278→0.135、累計 −27.8pt）、OD
  （0.494→0.404→0.225）。gold 証拠ターン数が多いカテゴリ（MH 平均 3.12、
  Multi 2.46）ほど落差が大きく、「証拠1件あたりの最低トークン × 件数」が
  そのまま床になっている形。
- **単一証拠・状態系は粘る。** LME SSA は全予算 1.000、SSU は 0.984→0.984→0.969
  とほぼ無劣化。KU は 250 まで 0.972 を保ち 100 で 0.903。LoCoMo Temp も
  −4.4pt / −8.4pt と相対的に小さい。StateLedger の状態カード/加点と日付
  atom 化が効く領域は、少ないトークンでも証拠を「特定」できるためと読める。
- **SESSION は TURN より落ちにくい**（LoCoMo 100: SESSION 0.773 vs TURN 0.669）。
  セッション単位では当てられても、同一セッション内の全証拠ターンを
  100tok に収めきれない、という負け方が中心。
- AvgTok は全予算で予算の 96–99%（100tok でも 96.9 / 96.2）まで詰まっており、
  MaxTok = 予算ちょうどで超過ゼロ。つまり 100tok の劣化は「詰め不足」ではなく
  容量そのものの不足。

## 測定基盤（今回追加したもの）

エンジン本体のコードは変更していない。追加は新規ファイルのみ。

- **`scripts/bench_checkpoint.py`**（新規ラッパー）
  - 質問単位チェックポイント: 質問ごとに `q_<id>.json` を完了即書き。再開時は
    完了分をスキップ（途中死の損失は処理中の最大1問）。
  - 並列: 会話単位でワーカー（既定2）に静的分割し、索引は会話ごとに1回構築。
  - ステージ別計時: 索引構築（またはディスク復元）と質問＋詰め込みを分けて記録。
  - 索引ディスクキャッシュ: 会話フィンガープリント（エンジン自身の
    `_fingerprint`）＋エンジンコミット＋tokenizer backend をキーに
    `results/index-cache/` へ pickle 保存・復元。実測規模は 510 会話・約3.1GB。
  - 同一性検証: 500tok の dev サブセットで公式 runner の行と突合し、
    **LoCoMo 200/200・LME 199/199 で retrieved_turn_ids / used_tokens /
    全 recall 指標が完全一致（mismatch 0）**。キャッシュ復元後も同一結果。
- **`subsets/dev200.json`**: seed=42 固定・カテゴリ比例の層化サブセット
  （LoCoMo 200問 = MH28/Temp32/OD10/SH85/ADV45、LME 199問 =
  SSU28/SSA22/SSP12/Multi53/Temp53/KU31）。反復確認用。
- 途中の失敗と対処（正直な記録）:
  - 初回の smoke run はサービス再起動でプロセスプールごと終了
    （チェックポイント 0 件時点。再実行で完走）。
  - LME 100tok は2回 OOM kill された。原因はラッパー側のバグ: ディスク復元した
    索引を retriever の LRU キャッシュへ手動挿入する際、上限淘汰を迂回して
    索引が溜まり続けたこと。淘汰を強制するよう修正後、残り 310 問を完走
    （86 → 190 → 500 とチェックポイントから再開、結果の欠落なし）。

## ステージ別時間（ワーカー合算秒）

| 実行 | 索引構築 | 索引ディスク復元 | 質問＋詰め込み |
|---|---:|---:|---:|
| LoCoMo 全量（10会話） | 6.6（dev run で実測） | 1.4–1.8 / 回 | 250tok 309 / 100tok 280 |
| LME 全量（500会話） | 1,462（250tok 初回） | 195（100tok 最終再開分 310会話） | 250tok 691 / 100tok 199（同 310会話分） |

- LME は**索引構築が支配的**（250tok 実行ではステージ時間の約68%）。
  ディスクキャッシュにより2回目以降の予算ではこの分がほぼ消える
  （LoCoMo は 6.6s → 1.4–1.8s）。
- 参考: 公式 runner の 500tok 全量は壁時計 2,531 秒（ステージ分離なし）。
  LME 100tok の先行 190 問分は OOM で計時記録が残らなかった（上表は最終再開分のみ）。

## Colab 使用について

**今回は使用しなかった。** 基盤（キャッシュ＋チェックポイント runner）が
整った時点で、残りの全量パス（LoCoMo 250/100、LME 250/100）はすべて
このVMで完走済みだったため、逃がす対象が残らなかった。Colab CLI の存在は
`~/workspace/colab-cli-venv/bin/colab` に確認済み。キャッシュとチェックポイントは
通常ファイルなので、次回重い全量パス（4500tok 級や reader F1）を回す際は
そのまま Colab へ持ち込める形になっている。
