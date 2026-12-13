# neveremem engine（ChronoState ベース / 100tok 仕様）

neveremem の読み側検索エンジン。sahenjp の ChronoState（旧 ChronoResonance、
MIT License）を土台に、100tok 級の極小予算向けティア（micro tier）を追加したもの。

- 上流: https://github.com/sahenjp/chronostate （取り込み時点 `@381e116`）
- 帰属とライセンス: `NOTICE` / `LICENSE`（上流 MIT をそのまま保持）
- 上流 README: `README.upstream.md` / `README.upstream.ja.md`
- フォークの変更点: `FORK.md`

## 100tok 仕様（micro tier、予算 ≤150tok のみ）

上流は 500 / 4,500tok のみ実測公開で、100tok 域は未実測だった。
実測で特定した固定費（セッションヘッダ 8–9tok/セッションで予算の約1/4、
話者コロン、excerpt 下限6tokによる選択件数の床）に対して:

1. 日付のみヘッダ `[20May23]`（約5tok、セッション序数を落とす）
2. 話者コロン除去（話者名は保持）
3. excerpt 床/目標 6→4tok（候補≥12時）。resonance 上位3候補には
   目標8・下限6tok の厚い excerpt を保証
4. score-per-token 強化（coverage greedy のコスト指数 0.30→0.50）

250tok 以上はティア分岐により上流挙動のまま（dev200 で差分0件を確認）。

## 実測（全量、o200k、unit=turn、LoCoMo は adversarial 込み）

| 100tok | TURN | MEAN | SESSION | AvgTok | 予算超過 |
|---|---:|---:|---:|---:|---:|
| LoCoMo 上流ベースライン (n=1,986) | 0.669 | 0.715 | 0.773 | 96.9 | 0 |
| LoCoMo micro | **0.719** | **0.768** | **0.805** | 98.4 | 0 |
| LongMemEval-S 上流ベースライン (n=500) | 0.754 | 0.838 | 0.794 | 96.2 | 0 |
| LongMemEval-S micro | **0.806** | **0.874** | **0.839** | 98.0 | 0 |

カテゴリ別・ablation・reader 包含率プロキシの詳細は `MICRO-100TOK.md`、
ベースラインの劣化カーブは `BASELINE-100-250.md`。
LLM reader による回答 F1 は未実施（包含率プロキシのみ）。

## 使い方

```bash
cd engine
pip install -e ".[tokens,test]"
python3 -m pytest tests/ -q   # 164 passed / 3 skipped
```

ベンチ再現は `scripts/bench_checkpoint.py`（質問単位チェックポイント付き）と
`subsets/dev200.json`（seed=42 層化サブセット）を使う。データセットは
`scripts/download_datasets.py` で取得する（リポジトリには含めない）。
