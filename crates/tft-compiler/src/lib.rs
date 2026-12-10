#![forbid(unsafe_code)]

//! Cross-season data-driven compiler, spell bytecode lowerer, replay exporter, and CLI
//! for the TFT v3.0 combat stack (`tft-compiler`).

pub mod compiler;
pub mod error;
pub mod lowering;
pub mod replay;
pub mod spell;

pub use compiler::{CompiledMacroHooks, CompiledMatchup, SeasonCompiler, TeamMacroHook};
pub use error::CompileError;
pub use lowering::{
    apply_sim_config_overrides, build_sim_config, default_sim_config_overrides, EffectIdTable,
};
pub use replay::{capture_replay_frame, simulate_with_replay};
pub use spell::{compile_damage_formula, compile_spell_program};
