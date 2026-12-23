import NeruneVerify.OrderedField
import NeruneVerify.Vectors
import NeruneVerify.SemanticPreservation
import NeruneVerify.DeadAndIBP
import NeruneVerify.EditContract
import NeruneVerify.SmoothBounds
import NeruneVerify.TransformerCircuits
import NeruneVerify.VAELatent
import NeruneVerify.GANGame
import NeruneVerify.DiffusionDDIM
import NeruneVerify.CausalLMContract
import NeruneVerify.MultiLayerCausal
import NeruneVerify.CausalAbstraction
import NeruneVerify.ResourceBudget
import NeruneVerify.SynthesisSoundness
import NeruneVerify.ReverseSynthesisEquiv
import NeruneVerify.PartialResynthesis
import NeruneVerify.SemanticTransfer
import NeruneVerify.NeuralHLSIntegrated
import NeruneVerify.TokenizerSemantics
import NeruneVerify.GenerationContract
import NeruneVerify.TextCausalExtraction
import NeruneVerify.TextPartialResynthesis
import NeruneVerify.CrossTokenizerEquiv
import NeruneVerify.NaturalLanguageHLSIntegrated
import NeruneVerify.NeuralLinker
import NeruneVerify.FoundationalBounds
import NeruneVerify.Counterexamples
import NeruneVerify.BidirectionalDiffVerify
import NeruneVerify.SmoothDiffVerify
import NeruneVerify.LoopedTransformer
import NeruneVerify.SemanticSimplify
import NeruneVerify.Cycle3Theory

/-!
# NeruneVerify

Root entrypoint for Nerune's standalone Lean 4 (`v4.36.0`) formal verification experiment.
Zero `sorry`, zero custom axioms. Every theorem holds universally over any `[LinearOrderedField F]`
(including `ℝ` and `ℚ`), strictly distinct from finite-grid differential testing.
-/
