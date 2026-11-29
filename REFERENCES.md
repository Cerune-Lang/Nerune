# References and related work / 参考文献・関連研究

This is a starting bibliography for the Model Semantic IR investigation, not a systematic literature review or a claim of novelty.

Model Semantic IR 研究の出発点となった資料を記録します。網羅的な先行研究調査や新規性の証明ではありません。

## Research inspiration and related work

- [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) — research report dated November 2, 2026, cited as the motivation for [Nerune Issue #1](https://github.com/Cerune-Lang/Nerune/issues/1).
- [Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885) — related research shared in the Issue #1 discussion. [Project demonstrations](https://www.jiajunfan.com/projects/self-rewriting/). The study is distinct from Nerune's small-MLP experiments.
- [Issue #1 methodological feedback](https://github.com/Cerune-Lang/Nerune/issues/1#issuecomment-7081514227) — suggestion to fix effect and invariance evaluation inputs before editing and test both predictions after write-back.

## Related project design

- [Cerune: IR observability](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/observability.ja.md).
- [Cerune: semantic correspondence and program verification](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/lean-verification.ja.md).

## Nerune research artifacts

- [Research design](docs/model-semantic-ir-research-design.ja.md)
- [Experiments and observation records](experiments/model_semantic_ir/README.md)
- [Technical guide](docs/guide/README.ja.md)
- [Audit and corrections](docs/guide/01-audit-and-corrections.ja.md)
- [Citation metadata](CITATION.cff)

Please cite original research separately when relying on its results. The repository's citation identifies Nerune, not the works listed above.
