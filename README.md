# neveremem

LLM に長期記憶を持たせるための構造仕様と、読み側検索エンジン。
記憶はモデル自身が会話の後に書き込み、編集する。読み手は未来の同じモデルである。

書き側の成果物は記憶リポジトリ（Git 管理できるファイル群）と読み書きの手順。
読み側の検索エンジンは2ティアある。100tok 級の極小予算は `engine/` の
Python エンジン（sahenjp の ChronoState、旧 ChronoResonance、MIT を土台に
micro tier を追加。全量実測 100tok で LoCoMo TURN 0.719 /
LongMemEval-S TURN 0.806）。250tok 以上は Rust の `src/memory.rs`
（MemoryIndex。Babelea の検索エンジン v10 をそのまま移植したもので、
500tok 実測 LoCoMo TURN 86.1% / LongMemEval-S TURN 99.6%。ただし
≤8tok 抜粋のみを詰め、セッションヘッダ・話者名を予算に数えない
会計である点に注意）。詳細と再現手順は `engine/README.md`。

## 問題意識

- 指示文で「覚えろ」「思い出せ」と書くと、モデルは指示への追従を優先し、
  記憶を自分のものではなく参照データとして扱う（「覚えています」「前回おっしゃった」
  と、覚えたこと自体をわざわざ話に出す挙動になる）。
- 対策は規則を足すことではない。記憶の**形式と構造**で、効き方を決める。
  プロンプトに渡るのは読み書きの機械的手順だけで、行動規則は置かない。

## 設計原則

- **状態として持つ**: 記憶エントリは命令形で書かない。事実・出来事・意思は
  すべて一人称の宣言文（状態の記述）として書く。モデルは命令に従うのではなく、
  自分の状態を読んで振る舞う。
- **意思も記憶の一部**: 継続中の関心・約束・意図を、事実と同じ形式の
  エントリとして持つ（`SPEC.md` の intention）。次回以降の挙動は
  指示ではなくこの状態から出る。
- **メタデータは機械専用**: id・日付・重要度は索引と整理のためのもので、
  注入時には剥がす。モデルに渡るのは本文だけであり、引用対象の形をしない。
- **編集が原則、追記は例外**: 矛盾する新しい情報は、新規エントリではなく
  既存エントリの書き換えで処理する。記憶は育つもので、ログではない。
- **機械仕事は決定的処理**: 索引生成・減衰計算・重複候補の列挙はスクリプトが
  行い、モデルの仕事は判断と記述だけに限る。
- **プロンプトは最低限**: 読み側・書き側とも、モデルに渡す文面は
  `PROMPT.md` にある分だけ。それ以外に恒常的な指示文を持たない。

## ファイル

- `SPEC.md` — 構造仕様（保存形式、エントリ型、索引、注入、統合、減衰）
- `PROMPT.md` — モデルに渡す文面のすべて（読み側の注入形式と書き側の手順）
- `Cargo.toml` / `src/` — 機械仕事の Rust 実装（単一バイナリ `neveremem`、`cargo build --release` でビルド）
  - `neveremem index`（`src/build_index.rs`） — frontmatter から `index.json` と `INDEX.md` を機械生成する（件数・文字数上限での下位索引分割および任意 `parent` による最大 2 段の階層索引に対応）
  - `neveremem validate`（`src/validate.rs`） — 形式の決定的検証（必須フィールド、型、related の実在、重複 id、`parent` / `keywords` 形式、`--check-locked` で核の改変検知）
  - `neveremem inject`（`src/inject.rs`） — 注入テキストの生成（多言語 BM25＋任意 `keywords` の OR 加点 / `--profile roleplay|agent` / `--query` 発話全文 / 決定的 2 段 PRF / `event_date` 時間ブースト / `archive/` フォールバック / `--fatrag` 静的知識統合、frontmatter とラベルは付けない）
  - `neveremem ls` / `search` / `get`（`src/browse.rs`） — エージェント用途向けの段階的オンデマンド参照 CLI（階層索引閲覧・BM25+`keywords` メタデータ検索・frontmatter 全剥がし本文取得）
  - `neveremem decay`（`src/decay.rs`） — 減衰と archive 移動（べき等な日付計算、`--defer-distill-days` による蒸留猶予対応）
  - `neveremem duplicates`（`src/find_duplicates.rs`） — 同一型・同一 subject の重複／矛盾候補ペアを機械列挙する（多言語トークン Jaccard）
  - `neveremem prepare`（`src/prepare_consolidate.rs`） — 統合前に会話と関連する既存エントリ候補を全件から決定的に抽出する（`INDEX.md` 溢れ対策）
  - `neveremem gate`（`src/consolidate_gate.rs`） — 統合直後の検証・索引再生成・共起 `related` 自動補完（`--auto-link-related`）・重複検知・失敗時ロールバックを一括実行するゲート
- `eval/` — 仕様の検証ベンチマーク（`eval/run_eval.py`：想起・無言及・更新・自己設定言及率、`eval/run_locomo.py`：LoCoMo 形式 token-F1 / BLEU-1・ablation 計測）
- `multi.md` — 複数想定プロファイル（複数の人がいる場での subject の取り方と
  注入時の audience フィルタ）
- `emotion.md` / `relations.md` / `self.md` — 任意プロファイル
  （感情・人物関係・自己設定。いずれもプロンプトへの追加はなく、
  エントリの置き方と既存フィールドだけで実現する）
- `fatrag.md` — `fatrag` 連携プロファイル（静的知識の受け皿と動的記憶の統合注入）
- `examples/mini/` — エントリ6件の実例リポジトリ
- `examples/multi/` — 複数想定の実例（2人のユーザーがいるチャンネルの記憶）
- `examples/persona/` — ペルソナ向けプロファイルの実例（核の層・気分・関係）
- `tests/` — Rust 単体・仕様テスト（`cargo test`）および CLI end-to-end テスト（`python3 -m pytest tests/ -q`）
- `engine/` — 読み側検索エンジン 100tok ティア（Python）。sahenjp の
  ChronoState（MIT、`engine/NOTICE`・`engine/LICENSE`）ベース＋micro tier。
  実測と使い方は `engine/README.md`
- `src/memory.rs` ほか — 読み側検索エンジン 250tok 以上ティア（Rust、
  MemoryIndex）。Babelea（deshihito/Babelea、MIT、同著者）commit `7887fc0`
  の検索エンジンだけを移植したもの（fact store 等の知識層は含まない）。
  ベンチは `examples/mem_retrieval_bench.rs`、eval TSV 生成は
  `engine/scripts/make_mem_eval_tsv.py`

統合（書き側）はモデルが `PROMPT.md` の書き側プロンプトでエントリを編集し、
直後に `neveremem index` と `neveremem validate`（または `neveremem gate`）を回して閉じる。判断はモデル、
機械仕事はバイナリ、という分担である。

## fatrag との違い

fatrag は静的な知識の受け皿（検索が役割）であり、書き手は構築エージェント、
中身は変わらない。neveremem は動的な記憶であり、書き手は会話したモデル自身、
中身は会話のたびに編集され、古い記憶は減衰し、意思を含む。
