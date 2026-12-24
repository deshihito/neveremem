# neveremem

LLM の長期記憶のための保存形式の仕様と、その読み書きに使う道具。
記憶は Markdown ファイルの集まり（記憶リポジトリ）として持ち、モデル自身が
会話の後にエントリを書き換える。索引生成・検証・検索・減衰などの機械仕事は
決定的な CLI が行う。

## 構成

- `SPEC.md` — 保存形式の仕様（レイアウト、エントリ型、frontmatter、索引、注入、統合、減衰）
- `PROMPT.md` — モデルに渡す文面（読み側の注入形式と書き側の手順）。モデルに渡るのはこれだけ
- `src/` — Rust 実装。単一バイナリ `neveremem`（下記 CLI）と、読み側検索エンジン `MemoryIndex`（`src/memory.rs`）
- `engine/` — 読み側検索エンジンの Python 実装（100tok 級の予算向け）。sahenjp の ChronoState（MIT）を土台に micro tier を追加したもの。詳細は `engine/README.md`
- `examples/mini/` `examples/multi/` `examples/persona/` — 記憶リポジトリの実例
- `multi.md` `emotion.md` `relations.md` `self.md` `fatrag.md` — 任意プロファイル（複数想定、感情、人物関係、自己設定、fatrag 連携）
- `eval/` — 評価ハーネス（想起・言及率の計測、LoCoMo 形式の計測）
- `tests/` — Rust テストと Python の CLI テスト

## 使い方

ビルド:

```bash
cargo build --release   # target/release/neveremem
```

実例リポジトリで動かす:

```bash
./target/release/neveremem validate examples/mini
# entries=6 warnings=0 failures=0

./target/release/neveremem inject examples/mini 京都
# キーワードに関連するエントリ本文と active な intention が、
# frontmatter・ラベルなしの本文だけで出力される
```

読み側は `inject` の出力をそのままプロンプトに入れる。書き側は、会話の後に
モデルが `PROMPT.md` の書き側手順でエントリを編集し、最後に
`neveremem gate <memory-repo>`（検証・索引再生成・重複検知・失敗時ロールバック）
を回して閉じる。

### CLI

| コマンド | 用途 |
|---|---|
| `index <repo>` | frontmatter から `index.json` と `INDEX.md` を生成する |
| `validate <repo> [--check-locked]` | 形式の検証（必須フィールド、型、related の実在、重複 id 等） |
| `inject <repo> [options] [keywords...]` | 注入テキストの生成。`--query <発話>`、`--profile roleplay\|agent`、`--max-tokens N`、`--fatrag <dir>` 等 |
| `ls <repo>` / `search <repo> <query>` / `get <repo> <id>...` | 索引の閲覧、検索、本文取得（`--json` 対応） |
| `prepare <repo> (--text <str> \| --file <path>)` | 統合前に関連する既存エントリ候補を抽出する |
| `gate <repo>` | 統合直後の検証・索引再生成・重複検知・ロールバックを一括実行する |
| `duplicates <repo>` | 同一型・同一 subject の重複／矛盾候補ペアを列挙する |
| `decay <repo> [--dry-run]` | 減衰を適用し、古いエントリを `archive/` へ移す |
| `distill <repo>` | episode から fact への蒸留候補を処理する |

各コマンドのオプションは `neveremem <command> --help` で確認できる。

## 記憶リポジトリの形式

```
<memory-repo>/
  INDEX.md        上位索引（機械生成）
  index.json      機械可読索引（機械生成）
  entries/
    <entry-id>.md   記憶エントリ（1ファイル = 1エントリ）
  archive/          減衰して退避したエントリ
```

エントリは Markdown + frontmatter。frontmatter は機械専用で、注入時には剥がされ、
モデルに渡るのは本文だけ。

```markdown
---
id: counterpart-likes-spicy
type: fact
subject: counterpart
updated: 2026-12-06
salience: 3
status: active
related: [trip-kyoto-plan]
---

相手は辛い物が好きだ。激辛は避ける。
```

型は3つ。`fact`（安定した知識）、`episode`（出来事）、
`intention`（継続中の関心・約束・次にやるつもりのこと）。
本文は一人称の宣言文で書く。詳細は `SPEC.md`。

## 読み側検索エンジンと実測

会話履歴から証拠ターンを小さいトークン予算で引くための検索エンジンが2つある。
指標 TURN は「証拠ターンが予算内に含まれている割合」で、回答品質の実測ではない。

- 100tok 級: `engine/` の Python エンジン（ChronoState ベース + micro tier）。
  全量実測（o200k）で 100tok 予算時 LoCoMo TURN 0.719（n=1,986）、
  LongMemEval-S TURN 0.806（n=500）。予算超過 0 件。
- 250tok 以上: `src/memory.rs` の `MemoryIndex`（Rust）。
  Babelea の検索エンジン v10（commit `7887fc0`）を移植したもの。
  全量実測（o200k、空 gold 除外）で 500tok 予算時 LoCoMo TURN 86.1%（n=1,977）、
  LongMemEval-S TURN 99.6%（n=479）。

注意:

- 2つのエンジンは予算の数え方が違う。`MemoryIndex` は ≤8tok の抜粋だけを詰め、
  セッションヘッダと話者名を予算に数えないため、同じ予算でも入る本数が多い。
  数字を直接比べることはできない。
- `MemoryIndex` の重みは LoCoMo / LongMemEval-S を見ながら調整された値で、
  未知のコーパスへの汎化は未証明。
- LLM reader による回答 F1 は未実施。

再現手順とカテゴリ別の数字は `engine/README.md`。

## テスト

```bash
cargo test
python3 -m pytest tests/ -q
cd engine && pip install -e ".[tokens,test]" && python3 -m pytest tests/ -q
```

## ライセンス

MIT（`LICENSE`）。`engine/` は上流 ChronoState の MIT ライセンスと帰属を
`engine/NOTICE` / `engine/LICENSE` に保持している。
