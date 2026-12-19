# References and related work / 参考文献・関連研究

This is a starting bibliography for the Model Semantic IR investigation, not a systematic literature review or a claim of novelty.

Model Semantic IR 研究の出発点となった資料を記録します。網羅的な先行研究調査や新規性の証明ではありません。

## Research inspiration and related work

- [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) — research report dated November 2, 2026, cited as the motivation for [Nerune Issue #1](https://github.com/Cerune-Lang/Nerune/issues/1).
- [Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885) — related research shared in the Issue #1 discussion. [Project demonstrations](https://www.jiajunfan.com/projects/self-rewriting/). The study is distinct from Nerune's small-MLP experiments.
- [Issue #1 methodological feedback](https://github.com/Cerune-Lang/Nerune/issues/1#issuecomment-7081514227) — suggestion to fix effect and invariance evaluation inputs before editing and test both predictions after write-back.

## Related-work reading map / 関連研究の調査リスト

Initial survey: 2026-11-29. The notes below explain why each work may be useful to Nerune, rather than asserting equivalence, priority, or novelty. This is a reading list based on publication and project descriptions, not a completed technical comparison or an independent reproduction.

2026-11-29 時点の予備的な調査リストです。各文献と Model Semantic IR の接点を記録しています。査読の有無は掲載先に依存し、特に新しい arXiv 論文はプレプリントとして扱います。

### Symbolic representations and ReLU geometry / 記号表現・ReLU の幾何学

Priority: compare these with the current small-ReLU-MLP experiments first.

- [A Symbolic Neural Network Representation and its Application to Understanding, Verifying, and Patching Networks](https://arxiv.org/abs/1908.06223) (2019 preprint), Sotoudeh and Thakur — symbolic restrictions of piecewise-linear networks, analysis and repair; a particularly relevant baseline for the current IR.
- [SyReNN: A Tool for Analyzing Deep Neural Networks](https://arxiv.org/abs/2101.03263) (TACAS 2021; [extended journal version](https://thakur.cs.ucdavis.edu/bibliography/STTT2023.html)) — tooling for computing symbolic representations on restricted input domains.
- [Mechanistic Interpretability of ReLU Neural Networks Through Piecewise-Affine Mapping (Re3)](https://doi.org/10.1007/s10994-025-06957-0) (2026) — exact piecewise-affine mappings and local interpretation; compare with region tables and coverage.
- [Shallow Univariate ReLU Networks as Splines: Initialization, Loss Surface, Hessian, and Gradient Flow Dynamics](https://doi.org/10.3389/frai.2022.889981) (2022) — breakpoint/slope parameterization and the relationship between learned functions and training dynamics.
- [Tropical Geometry of Deep Neural Networks](https://arxiv.org/abs/1805.07091) (ICML 2018), Zhang, Naitzat, and Lim — exact isomorphism between feedforward ReLU networks and tropical rational maps (differences of convex max-affine functions); theoretical foundation for canonical CPWL decomposition and exponential depth expressivity.
- [The Real Tropical Geometry of Neural Networks for Binary Classification](https://arxiv.org/abs/2403.11871) (TMLR 2024), Brandenburg, Loho, and Montúfar — parameter-space subdivisions, classification fans, and normal fans of activation polytopes for binary ReLU classifiers.

### Functional equivalence, hidden symmetries, and identifiability / 関数等価性・隠れ対称性・識別可能性

- [Functional vs. parametric equivalence of ReLU networks](https://iclr.cc/virtual_2020/poster_Bylx-TNKvH.html) (ICLR 2020), Phuong and Lampert — permutation and positive-rescaling symmetries and conditions for identifiability. Relevant to canonicalization; these symmetries do not exhaust all functional equivalences in general.
- [Local Identifiability of Deep ReLU Neural Networks: the Theory](https://arxiv.org/abs/2206.07424) (NeurIPS 2022) and [Parameter Identifiability of a Deep Feedforward ReLU Neural Network](https://arxiv.org/abs/2112.12982) (*Machine Learning* 2023), Bona-Pellissier, Bachoc, and Malgouyres — local lifting operators and computable parameter-Jacobian rank conditions for testing local identifiability modulo trivial symmetries.
- [Hidden Symmetries of ReLU Networks](https://arxiv.org/abs/2306.06179) (ICML 2023), Grigsby, Lindsey, and Rolnick — formal characterization of non-trivial hidden symmetries beyond permutation and positive rescaling, and batch functional dimension; explains why layerwise canonicalization cannot resolve `OPEN-5` for general $L \ge 2$ networks.

### Provable network repair / 形式的なネットワーク修復

- [Provable Repair of Deep Neural Networks (PRDNN)](https://arxiv.org/abs/2104.04413) (PLDI 2021) — weight repair subject to specifications.
- [Architecture-Preserving Provable Repair of Deep Neural Networks (APRNN)](https://arxiv.org/abs/2304.03496) (PLDI 2023) — provable repair while retaining the architecture; a baseline for write-back without adding parameters.
- [Sound and Complete Neural Network Repair with Minimality and Locality Guarantees (REASSURE)](https://arxiv.org/abs/2110.07682) (ICLR 2022) — repair with locality and minimality guarantees under the method's assumptions; compare with edit effects and invariance.

### Program extraction and neural decompilation / プログラム抽出・逆コンパイル

- [Tracr: Compiled Transformers as a Laboratory for Interpretability](https://arxiv.org/abs/2301.05062) (NeurIPS 2023) — compiles RASP programs into transformer weights; useful for fixtures with known semantics, not extraction from arbitrary learned models.
- [Learning Transformer Programs](https://arxiv.org/abs/2306.01128) (2023) — trains specially designed transformers that can be converted to readable discrete programs.
- [Neural Decompiling of Tracr Transformers](https://arxiv.org/abs/2410.00061) (2024 preprint) — learns to recover RASP programs from Tracr-generated weights; limited to the compiled-model setting.
- [Opening the AI Black Box: Distilling Machine-Learned Algorithms into Code (MIPS)](https://doi.org/10.3390/e26121046) (2024) — proof-of-concept program synthesis informed by mechanistic interpretation of trained networks.
- [Discovering Interpretable Algorithms by Decompiling Transformers to RASP (D-RASP)](https://proceedings.mlr.press/v306/huang26b.html) (ICML 2026; [project examples](https://lacoco-lab.github.io/home/decompiling_transformers/)) — transformer reparameterization and causal interventions to extract compact algorithms; relevant to future extensions beyond MLPs.

### Mechanistic interpretability and causal abstraction / 機構的解釈可能性・因果的抽象化

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017), Vaswani et al. — Scaled Dot-Product Attention and Transformer residual architecture (foundation for Phase 6a and `tensor_graph`).
- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (2021), Elhage et al. — QK (`W_Q W_K^T`) and OV (`W_V W_O`) bilinear circuits and residual-stream decomposition (basis for Phase 6a `GL(d)` gauge invariance theorems T15–T16 and NABI Communication Map).
- [Talking Heads: Understanding Inter-layer Communication in Transformer Language Models](https://arxiv.org/abs/2406.09519) (2024), Merullo, Eickhoff, and Pavlick — low-rank inter-layer communication subspaces in trained Transformers (direct motivation for Nerune's NABI Communication Map and RW-PCA analysis).
- [The Communication Map of a Transformer](https://arxiv.org/abs/2608.22007) (2026 preprint; [code](https://github.com/richardzhewang/communication-map)), Richard Zhe Wang — extracting whole-model latent weight-space communication pathways across 18 connection classes and causally essential low-dimensional subspaces (direct motivation for `nabi_comm_map.py` and NABI Free Register extraction).
- [Locating and Editing Factual Associations in GPT (ROME)](https://arxiv.org/abs/2202.05262) (NeurIPS 2022), Meng et al. — rank-one FFN weight editing in Transformers; relevant comparison for Phase 6a FFN dead-lane editing and `LN2` coupling limits.
- [AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models](https://arxiv.org/abs/2410.02355) (ICLR 2025 Oral), Fang et al. — projecting sequential weight updates onto the null space of preserved key activations $K_0$; direct theoretical and empirical comparison with Nerune's certified dead-lane / read-only slot allocation and OOD boundaries.
- [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895) (2022), Olsson et al. — multi-layer attention composition and induction-head associative recall requiring $\ge 2$ layers (basis for Phase 8b Theorems T33–T34 and Counterexample CE11).
- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) (ICLR 2014), Kingma and Welling — Variational Autoencoder (VAE) reparameterization trick and ELBO (foundation for Phase 7a).
- [Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://arxiv.org/abs/1811.12359) (ICML 2019), Locatello et al. — orthogonal latent-space non-identifiability under isotropic Gaussian priors (basis for Phase 7a Theorem T21 and Counterexample CE7).
- [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661) (NeurIPS 2014), Goodfellow et al. — minimax adversarial game and equilibrium discriminator $D^* = 1/2$ (Phase 7b Theorem T25).
- [Wasserstein GAN](https://arxiv.org/abs/1701.07875) (ICML 2017), Arjovsky, Chintala, and Bottou — 1-Lipschitz critic formulation (Phase 7b).
- [Which Training Methods for GANs do actually Converge?](https://arxiv.org/abs/1801.04406) (ICML 2018), Mescheder, Geiger, and Nowozin — Dirac-GAN simultaneous GDA instability (basis for Phase 7b Theorem T27 and Counterexample CE8).
- [Denoising Diffusion Probabilistic Models (DDPM)](https://arxiv.org/abs/2006.11239) (NeurIPS 2020), Ho, Jain, and Abbeel — closed-form forward noising process $q(x_t \mid x_0)$ and noise-prediction objective (Phase 7c).
- [Denoising Diffusion Implicit Models (DDIM)](https://arxiv.org/abs/2010.02502) (ICLR 2021), Song, Meng, and Ermon — deterministic ($\eta = 0$) reverse trajectory recovery and $x_0$-prediction error amplification (basis for Phase 7c Theorems T28–T30 and Counterexample CE9).
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (ICLR 2023), Lipman, Chen, Ben-Hamu, Nickel, and Le — continuous-time probability-path formulation closely related to deterministic DDIM trajectories.
- [Transcoders find interpretable LLM feature circuits](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2b8f4db0464cc5b6e9d5e6bea4b9f308-Abstract-Conference.html) (NeurIPS 2024) — sparse approximations and feature circuits for transformer MLPs; relevant to approximate semantic units.
- [Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/) (Transformer Circuits Thread, 2025), Anthropic — cross-layer transcoders and attribution graphs for tracing computational steps inside production-scale LLMs.
- [Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability](https://www.jmlr.org/papers/v26/23-0058.html) (JMLR 2025), Geiger et al. — formal correspondence between low- and high-level causal models; relevant to assessing whether a proposed semantic unit supports faithful interventions rather than only predictive descriptions (basis for Phase 9a Theorem T35 and Counterexample CE12).
- [Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations (DAS)](https://arxiv.org/abs/2303.02536) (CLeaR 2024), Geiger, Wu, Potts, Icard, and Goodman — orthogonal rotated subspace interchange interventions for recovering causal variables from dense trained representations (basis for Phase 9b and Theorem T36).
- [MIB: A Mechanistic Interpretability Benchmark](https://arxiv.org/abs/2504.13151) (ICML 2025), Mueller, Geiger et al. — standardized two-track evaluation (circuit localization and causal variable localization) confirming supervised causal alignment (DAS) over unsupervised probe/SAE baselines.
- [Tracr: Compiled Transformers as a Laboratory for Interpretability](https://arxiv.org/abs/2301.05062) (NeurIPS 2023), Lindner, Kramár, Farquhar, Rahtz, McGrath, and Mikulik — compiling human-written RASP programs into Transformer weights; key related work for Neural HLS forward synthesis.
- [Tracr-Injection: Distilling Algorithms into Pre-trained Language Models](https://arxiv.org/abs/2505.10719) (2025 preprint), Vergara et al., and [Neural Decompiling of Tracr Transformers](https://arxiv.org/abs/2410.00061) (2024 preprint), Thurnherr et al. — closely related to reverse synthesis and injecting compiled algorithms into pre-trained residual subspaces; see [Neural HLS positioning](docs/specs/neural-hls.ja.md) for conceptual distinctions.

### Formal semantics, differential verification, and equivalence checking / 形式意味論・差分検証・等価性検証

- [Efficient Neural Network Robustness Certification with General Activation Functions (CROWN)](https://arxiv.org/abs/1811.00866) (NeurIPS 2018), Zhang, Weng, Chen, Hsieh, and Daniel — adaptive linear relaxation backward bound propagation for certified neural verification.
- [ReluDiff: Differential Verification of Deep Neural Networks](https://arxiv.org/abs/2001.03662) (ICSE 2020), Paulsen, Wang, and Wang — coupled forward/backward differential interval propagation for bounding output differences between related ReLU networks.
- [On Neural Network Equivalence Checking using SMT Solvers (NNEquiv)](https://arxiv.org/abs/2203.11629) (FORMATS 2022), Eleftheriadis, Kekatos, Katsaros, and Tripakis — formal $\varepsilon$-equivalence and Top-1 equivalence checking between original and modified neural networks.
- [Revisiting Differential Verification: Equivalence Verification with Confidence (VeryDiff)](https://arxiv.org/abs/2410.20207) (TACAS 2025; DOI `10.1007/978-3-031-90653-4_13`), Teuber, Kern, Janzen, and Beckert — differential zonotope abstract domain and confidence/margin-based Top-1 equivalence across continuous regions; direct inspiration for Nerune's continuous-domain bidirectional translation validator.
- [TorchLean: Formalizing Neural Networks in Lean](https://arxiv.org/abs/2602.22631) (2026 preprint; [implementation](https://github.com/lean-dojo/TorchLean)) — shared formal semantics for network execution and verification (IBP, CROWN/LiRPA, and Float32/real rounding boundaries); relevant to domain-scoped contracts and the distinction between real and floating-point arithmetic.

### Looped / recurrent-depth transformers / ループ型・再帰深度 Transformer

- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn)](https://arxiv.org/abs/2502.05171) (NeurIPS 2025), Geiping, McLeish, Jain, Kirchenbauer, et al. — prelude–recurrent-block–coda architecture with test-time latent reasoning depth and randomized unrolling.
- [Scaling Latent Reasoning via Looped Language Models (Ouro)](https://arxiv.org/abs/2510.25741) (2025 preprint; [project](https://ouro-llm.github.io/)), Zhu et al. — pre-trained Looped Language Models (1.4B/2.6B) with entropy-regularized adaptive exit depth matching larger dense models.
- [LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation](https://arxiv.org/abs/2602.11451) (ICLR 2026), Jeddi, Ciccone, and Taati — shortcut-consistency training and step-size conditioning enabling budget-elastic recursion counts without retraining.
- [DeepLoop: Depth Scaling for Looped Transformers](https://arxiv.org/abs/2607.13491) (2026 preprint), Li, Zhang, Guo, Gu, and Wang — formalizes the tied-depth effect under repeated parameter visits and derives loop-aware residual scaling rules ($\alpha = (2N)^{1/2}, \beta = (8N)^{-1/2}$).
- [Looped Transformers under the Jacobian Lens: Does the Global Workspace Survive Recurrence?](https://arxiv.org/abs/2609.01924) (2026 preprint), Wang and Reid — mechanistic interpretability of Ouro-2.6B and Huginn-0125 across loop boundaries, contrasting state rebuilding vs. sliding-window causal transport.

### Weight-space programming and Jiajun Fan's related research / 重み空間プログラミングと Jiajun Fan 氏の関連研究

The motivating Weight-Space Programming report and *Language Models Can Rewrite Their Own Weights* are linked above. The latter was shared directly in the Issue #1 discussion. For additional publications, see [Jiajun Fan's publication list](https://www.jiajunfan.com/publications/).

Directly relevant to weight editing:

- [Keel: A Frontier Model Teaches a Vision-Language Model by Rewriting Its Weights](https://arxiv.org/abs/2611.25257) (2026 preprint) — agent-guided diagnosis and direct weight repair in vision-language models; relevant to linking internal analysis with edits.
- [Interpretable weight-space programming builds transparent transformers and brain encoding models (iWSP)](https://arxiv.org/abs/2611.18114) (2026 preprint), Mehta, Singh, Xu, Antonello, Flinker, Mesgarani, Bonner, Jojic, and Gao — LLM agents iteratively hand-craft transparent model weights in code without backpropagation, achieving compact high-accuracy algorithmic transformers and uncovering scientific data confounds (e.g., fMRI/ECoG); motivates Nerune's CEGIS-style Verified-iWSP diagnostic feedback loop (counterexample witnesses rather than LLM-audit-only evaluation).
- [Self-Upgrading Embodied Agents](https://arxiv.org/abs/2611.31117) (2026 preprint; [project](https://www.jiajunfan.com/projects/self-upgrading/)) — agents diagnose failures, propose weight updates and assess them on reserved tasks; relevant to sequential edits and behavioral evaluation.

Broader context for self-improvement and evaluation (not semantic IR or direct-weight-editing baselines):

- [AudioRSI: Recursively Self-Improving Audio Reasoners](https://arxiv.org/abs/2610.36578) (2026 preprint; [project](https://www.jiajunfan.com/projects/audiorsi/)) — recursive process-reward improvement through reinforcement learning.
- [Decision Models Are General-Purpose Process Reward Models](https://arxiv.org/abs/2611.27068) (2026 preprint) — decision-model-based process rewards for evaluation and optimization.
- [Adaptive Divergence Regularized Policy Optimization for Fine-tuning Generative Models](https://arxiv.org/abs/2510.18053) (NeurIPS 2025) — adaptive regularization during generative-model fine-tuning.
- [Online Reward-Weighted Fine-Tuning of Flow Matching with Wasserstein Regularization](https://arxiv.org/abs/2502.06061) (ICLR 2025) — reward optimization and stability in continuous generative-model fine-tuning.

### Methodological feedback and comparison questions / 助言と比較課題

[Jiajun Fan (@markerthu)'s Issue #1 comment](https://github.com/Cerune-Lang/Nerune/issues/1#issuecomment-7081514227) suggested reserving inputs predicted to change and inputs predicted to remain invariant before any weight edit, then evaluating both predictions after write-back. Nerune's [Phase 1–4c progress report](https://github.com/Cerune-Lang/Nerune/issues/1#issuecomment-7249837672) documents the extension to effect (E), invariance (I), boundary (B), and out-of-distribution evaluation. This is methodological feedback, separate from bibliographic citation of the author's research; it does not imply endorsement or collaboration.

Key comparison questions for further reading and experiments:

- Can the IR recover useful structures independently of parameter permutation and rescaling? How does this differ from a faithful functional representation?
- When are edits realizable in the original architecture, and how do direct write-back, provable repair, fine-tuning, and retraining compare?
- Do domain, uncertainty, and provenance metadata support meaningful pre-edit predictions, explicit rejection, and verification of side effects?
- Can approximate or causal semantic units extend beyond shallow ReLU networks without overstating their guarantees?

The current Nerune experiments and the large-model self-rewriting studies address different scales and questions. Neither an arbitrary-model decompiler nor a general bidirectional semantic IR is established by these references or the current Nerune results.

## Related project design

- [Cerune: IR observability](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/observability.ja.md).
- [Cerune: semantic correspondence and program verification](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/lean-verification.ja.md).

## Nerune research artifacts

- [Research design](docs/archive/model-semantic-ir-research-design.ja.md)
- [Experiments and observation records](experiments/model_semantic_ir/README.md)
- [Technical guide](docs/guide/README.ja.md)
- [Audit and corrections](docs/guide/01-audit-and-corrections.ja.md)
- [Citation metadata](CITATION.cff)

Please cite original research separately when relying on its results. The repository's citation identifies Nerune, not the works listed above.
