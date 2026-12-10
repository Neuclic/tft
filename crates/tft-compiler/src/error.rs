//! Explicit fail-loud compilation errors for `tft-compiler`.

use tft_schema::{LoadError, RoleKey, ValidationError};
use tft_sim_core::SimError;
use thiserror::Error;

/// Errors returned while loading, validating, or lowering a season data pack or matchup.
#[derive(Debug, Error)]
pub enum CompileError {
    #[error(transparent)]
    Load(#[from] LoadError),

    #[error("data pack validation failed with {} error(s): {}", .0.len(), format_validation_errors(.0))]
    DataPackValidation(Vec<ValidationError>),

    #[error("matchup validation failed with {} error(s): {}", .0.len(), format_validation_errors(.0))]
    MatchupValidation(Vec<ValidationError>),

    #[error("unknown champion ID `{0}`")]
    UnknownChampion(String),

    #[error("unknown item ID `{0}`")]
    UnknownItem(String),

    #[error("unknown trait ID `{0}`")]
    UnknownTrait(String),

    #[error("unknown augment ID `{0}`")]
    UnknownAugment(String),

    #[error("manifest missing role configuration for `{0:?}`")]
    MissingRoleConfig(RoleKey),

    #[error("champion `{champion_id}` references unregistered combat hook `{hook_name}`")]
    UnknownCombatHook {
        champion_id: String,
        hook_name: String,
    },

    #[error("champion `{champion_id}` spell references missing or empty var `{var_name}`")]
    MissingSpellVar {
        champion_id: String,
        var_name: String,
    },

    #[error("invalid formula term on champion `{champion_id}`: {reason}")]
    InvalidFormula {
        champion_id: String,
        reason: String,
    },

    #[error("value reference `{var_name}` is not allowed outside champion spell context ({context})")]
    UnexpectedSpellVar { var_name: String, context: String },

    #[error("champion `{champion_id}` compiled spell has {step_count} steps, exceeding MAX_ABILITY_STEPS ({max_steps})")]
    SpellStepLimitExceeded {
        champion_id: String,
        step_count: usize,
        max_steps: usize,
    },

    #[error("champion `{champion_id}` RepeatSteps nesting exceeds hardware loop counter depth ({max_depth})")]
    RepeatNestingLimitExceeded {
        champion_id: String,
        max_depth: usize,
    },

    #[error("invalid board placement for {team} unit at ({row}, {col})")]
    InvalidTile {
        team: &'static str,
        row: u8,
        col: u8,
    },

    #[error("fixed simulation capacity `{resource}` exceeded while compiling {context}")]
    CapacityExceeded {
        resource: &'static str,
        context: String,
    },

    #[error(transparent)]
    Sim(#[from] SimError),
}

fn format_validation_errors(errors: &[ValidationError]) -> String {
    let preview: Vec<String> = errors.iter().take(5).map(|e| e.to_string()).collect();
    if errors.len() > 5 {
        format!("{} (+{} more)", preview.join("; "), errors.len() - 5)
    } else {
        preview.join("; ")
    }
}
