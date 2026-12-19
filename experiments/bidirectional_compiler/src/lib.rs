//! Minimal bidirectional compiler & observation harness for Nerune Issue #1:
//!   Cerune Source <-> Cerune HIR (`cerune_lang::ir::Program`) <-> Model Semantic IR <-> ReLU MLP.

pub mod bundle;
pub mod common_semantic_ir;
pub mod deep_model;
pub mod diagnostics;
pub mod diff_verify;
pub mod hir_to_ir;
pub mod identifiability;
pub mod ir_simplify;
pub mod ir_to_nn;
pub mod ir_to_source;
pub mod looped_transformer;
pub mod model;
pub mod nabi_bundle;
pub mod neir;
pub mod neir_bundle;
pub mod neir_v2;
pub mod nerune_ir_text;
pub mod nerune_lib_bridge;
pub mod neural_linker;
pub mod neural_linker_experiments;
pub mod nn_to_ir;
pub mod overlay_bundle;
pub mod partial_patch;
pub mod semantic_ir;
pub mod smooth_diff_verify;
pub mod smooth_model;
pub mod tokenizer;
pub mod verify;
