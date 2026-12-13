# neveremem engine（2ティア: ChronoState ベース 100tok / MemoryIndex 250tok 以上）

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

## MemoryIndex ティア（Rust、250tok 以上）

`src/memory.rs` の `MemoryIndex` は、Babelea（deshihito/Babelea、MIT、
同著者）の検索エンジン v10（commit `7887fc0`）だけを抜いて移植したもの。
アルゴリズム・設定・重みは無変更で、依存する `normalize` / `resolve` /
`tokenizer` と、エンジンが使う型だけに絞った `fact` を同梱する。
Babelea の fact store・atomize・pack 等の知識層は含まない。
neveremem の保存形式・書き側も変更していない。

仕組み: 書き時に日付正規化・話者ロール解析・形態素 stem（4-pass stemmer、
不規則動詞 lemma、ハイフン複合語）+ bigram + セッション暦日を索引し、
クエリ時に stem BM25、OOV fuzzy/prefix 回復、concept 展開、bigram 近接、
日付ウィンドウ照合、隣接ターン共鳴（±1/±2）、session gating、rare-stem
bridge（2-hop）、話者ロール帰属を合成して、submodular coverage で
ターンあたり ≤8tok の抜粋を予算内に詰める。

### 実測（全量、o200k、空 gold 除外: LoCoMo n=1,977 / LongMemEval-S n=479）

| 予算 | LoCoMo TURN | MEAN | SESSION | LME-S TURN | MEAN | SESSION |
|---|---:|---:|---:|---:|---:|---:|
| 100tok | 71.6 | 76.3 | 85.9 | 83.3 | 89.2 | 89.8 |
| 250tok | 79.8 | 84.6 | 91.1 | 95.0 | 97.0 | 96.8 |
| 500tok | 86.1 | 90.3 | 95.3 | 99.6 | 99.6 | 98.2 |

500tok は Babelea SPEC §13.3 の同条件再測定と完全一致（移植の忠実性確認）。
カテゴリ別 500tok TURN: LoCoMo C1 MH 45.2 / C2 Temp 90.6 / C3 OD 59.6 /
C4 SH 95.5 / C5 ADV 96.4、LME-S SSU 100 / SSA 100 / SSP 96.7 /
Multi 100 / Temp 99.2 / KU 100。

注意（数字の読み方）:

- 予算会計が ChronoState ティアと違う。MemoryIndex は ≤8tok の抜粋だけを
  詰め、セッションヘッダ・話者名を予算に数えない。TURN は証拠ターンが
  入っているかを見る指標なので、本数を多く詰める分だけ有利になる。
  読める文脈量や回答品質の実測ではない。
- 重みは LoCoMo / LongMemEval-S を見ながら反復調整された値で、未知の
  コーパスへの汎化は未証明。
- 100tok では micro tier（LoCoMo 0.719 / LME-S 0.806、ただし分母は
  n=1,986 / 500 表記で空 gold の扱いが異なる）と優劣が割れるため、
  100tok 級は従来どおり ChronoState micro tier が担う。
- eval TSV のターン本文に話者接頭辞（`Caroline: ...`）を付けると
  500tok LoCoMo は 88.9 / 92.7 / 95.9 まで上がる。Babelea のコミット
  記録値 88.8 / 92.7 / 95.9 はこの形式だったとみられ、§13.3 の
  86.1 との差はこれで説明がつく。上の表は接頭辞なし形式の値。

### 再現

```bash
python3 engine/scripts/download_datasets.py   # データ取得（リポジトリ外）
python3 engine/scripts/make_mem_eval_tsv.py <data_dir> <out_dir>
cargo run --release --example mem_retrieval_bench -- \
  <out_dir>/locomo_eval.tsv <out_dir>/lme_eval.tsv out.json 500
```
