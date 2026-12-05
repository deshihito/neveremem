# examples/persona

ペルソナ向けプロファイル（`self.md` / `emotion.md` / `relations.md`）の
実例。チャンネル常駐ペルソナの記憶リポジトリ。

- `self-core-stance` / `channel-core-premise` — 核の層。
  `depth: core` + `locked: true`。注入時は2件が区切りなしに
  1つの地の文へ融合される
- `self-mood` — 現在の気分。`pin: true` + `ttl_days: 2`
- `self-grown-interest` — 育つ層の自己知識。`pin: true`
- `rel-self-alice` / `rel-alice-bob` — 関係エントリ
  （`subject: rel:<a>|<b>`）
- `alice-likes-spicy` — 通常の fact

## 触り方

```bash
python3 scripts/build_index.py examples/persona
python3 scripts/validate.py examples/persona

# 2026-12-06 時点の注入: core の融合文 + pin された気分と自己知識が出る
python3 scripts/inject.py examples/persona --today 2026-12-06

# 3日後: 気分は ttl を過ぎて出なくなる
python3 scripts/inject.py examples/persona --today 2026-12-09

# bob と話すとき、alice の話題が出れば関係エントリが効く
python3 scripts/inject.py examples/persona --with user:bob --today 2026-12-06 alice
```
