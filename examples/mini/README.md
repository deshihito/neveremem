# examples/mini

小さな記憶リポジトリの実例。エントリ6件:

- fact ×2（相手の好み・生活リズム）
- episode ×2（京都旅行の計画、古いラーメンの episode）
- intention ×2（宿の候補を出す、電車を調べる。どちらも active）

## 触り方

```bash
# 索引の生成と検証
python3 scripts/build_index.py examples/mini
python3 scripts/validate.py examples/mini

# 注入（キーワード「京都」に関連する本文 + active な intention が、
# ラベルなし・本文だけで出る）
python3 scripts/inject.py examples/mini 京都

# 減衰の予行演習（2026-12-06 時点では、古い episode が archive 行きになる）
python3 scripts/decay.py examples/mini --today 2026-12-06 --dry-run
```

統合（書き側）は、会話の後にモデルが `PROMPT.md` の書き側プロンプトで
エントリを編集し、最後に `build_index.py` と `validate.py` を回す。
