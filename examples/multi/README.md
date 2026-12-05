# examples/multi

複数想定プロファイル（`multi.md`）の実例。
2人のユーザー（alice / bob）がいるチャンネルの、ペルソナの記憶リポジトリ。

- `alice-likes-spicy` — fact、`subject: user:alice`
- `bob-early-riser` — fact、`subject: user:bob`
- `channel-game-night` — episode、`subject: shared`
- `gift-for-alice-intention` — intention、`subject: self` + `for: user:alice`
- `channel-recap-intention` — intention、`subject: self`（相手を限定しない）

## 触り方

```bash
python3 scripts/build_index.py examples/multi
python3 scripts/validate.py examples/multi

# alice と話すとき: alice の記憶と、alice 向けの intention が効く
python3 scripts/inject.py examples/multi --with user:alice 辛い

# bob と話すとき: alice の個人エントリは混ざらない
python3 scripts/inject.py examples/multi --with user:bob 辛い

# ただし話題が alice に及べば（mention trigger）、bob 相手でも効く
python3 scripts/inject.py examples/multi --with user:bob alice 辛い
```
