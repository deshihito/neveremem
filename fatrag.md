# fatrag.md — fatrag 連携プロファイル（任意）

静的知識ベースである `fatrag`（受け皿リポジトリ）と、動的記憶である
`neveremem`（記憶リポジトリ）を併用するための追加仕様。
`SPEC.md` が土台であり、プロンプトへの行動規則の追加は行わない。

## 役割分担

| 層 | リポジトリ | 書き手 | 中身 |
|---|---|---|---|
| 静的知識 | `fatrag` 受け皿 | 構築エージェント | 社内DBスキーマ、規程、文書、コード等の原文 pack（会話では書き換えない） |
| 動的記憶 | `neveremem` 記憶リポ | 会話したモデル自身 | 相手の好み・出来事・進行中の意思（`intention`）・気分・関係 |

**重複させない原則**: 受け皿（`fatrag`）にある静的知識は `neveremem` に
転記しない。`neveremem` には会話を通じて変化する事柄と意思だけを置く。

## 統合注入

`scripts/inject.py` に `--fatrag <receptacle-dir>` を渡すと、
`fatrag` の `index.json`（`packs`）から関連 pack を決定的に選び、
frontmatter を剥がした本文だけを `neveremem` の注入テキストへ合流させる。

注入順序（すべて無ラベル・本文のみ）:

1. **core 層**（`neveremem` の `depth: core`、融合）
2. **静的知識層**（`fatrag` の一致 pack 本文。既定上限 `--fatrag-max 3`、
   `--max-classification` で機密区分を制限可能）
3. **関連記憶層**（`neveremem` のキーワード / `--query` 一致 + 1-hop `related`）
4. **常時層**（`pin: true` + active な `intention`）

## 使い方

```bash
# 発話全文（--query）で動的記憶と fatrag 静的知識を同時に注入
python3 scripts/inject.py examples/persona \
  --with user:alice \
  --query "受注テーブルの定義を確認しつつ、辛いお店も探したい" \
  --fatrag /path/to/fatrag-receptacle \
  --max-classification internal
```

複数の `fatrag` 受け皿を同時に渡す場合は `--fatrag` を複数回指定できる。
