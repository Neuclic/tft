#![forbid(unsafe_code)]

//! Command-line tool (`tft-sim-cli`) for validating season data packs, exporting
//! dual-track frame-by-frame replay JSON files, and benchmarking simulation throughput.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;
use tft_compiler::{simulate_with_replay, SeasonCompiler};
use tft_schema::MatchupFile;
use tft_sim_core::{outcome_hash, run_combat, CombatWinner};

fn print_usage() {
    eprintln!(
        "Usage:\n  \
         tft-sim-cli validate --data <dir> [--matchup <file>]\n  \
         tft-sim-cli replay   --data <dir> --matchup <file> --out <replay.json>\n  \
         tft-sim-cli bench    --data <dir> --matchup <file> --runs <N>"
    );
}

fn take_flag_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    if *idx + 1 >= args.len() {
        return Err(format!("missing value for `{flag}`"));
    }
    *idx += 1;
    Ok(args[*idx].clone())
}

fn cmd_validate(args: &[String]) -> Result<(), String> {
    let mut data_dir: Option<PathBuf> = None;
    let mut matchup_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_dir = Some(PathBuf::from(take_flag_value(args, &mut i, "--data")?)),
            "--matchup" => {
                matchup_path = Some(PathBuf::from(take_flag_value(args, &mut i, "--matchup")?))
            }
            other => return Err(format!("unknown option `{other}` for `validate`")),
        }
        i += 1;
    }

    let data_dir = data_dir.ok_or_else(|| "missing required `--data <dir>`".to_string())?;
    let compiler = SeasonCompiler::from_dir(&data_dir).map_err(|e| e.to_string())?;
    let report = compiler.audit_report();

    println!(
        "[OK] DataPack validated: set={} patch={} champions={} items={} traits={} augments={} macro_rules={}",
        report.set_id,
        report.patch,
        report.champion_count,
        report.item_count,
        report.trait_count,
        report.augment_count,
        report.has_macro_rules
    );
    println!(
        "     Fidelity overall: exact={} approx={} todo={} (exact_ratio={:.1}%)",
        report.fidelity.overall.exact,
        report.fidelity.overall.approx,
        report.fidelity.overall.todo,
        report.fidelity.overall.exact_ratio() * 100.0
    );

    if let Some(mpath) = matchup_path {
        let matchup = MatchupFile::load_from_file(&mpath).map_err(|e| e.to_string())?;
        let compiled = compiler
            .compile_matchup(&matchup)
            .map_err(|e| e.to_string())?;
        println!(
            "[OK] Matchup compiled: {} units (blue={}, red={}), programs={}, static_buffs={}, macro_hooks={}",
            compiled.snapshot.units.len(),
            matchup.blue.units.len(),
            matchup.red.units.len(),
            compiled.registry.programs.len(),
            compiled.snapshot.buffs.len(),
            compiled.macro_hooks.total_count()
        );
    }

    Ok(())
}

fn cmd_replay(args: &[String]) -> Result<(), String> {
    let mut data_dir: Option<PathBuf> = None;
    let mut matchup_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_dir = Some(PathBuf::from(take_flag_value(args, &mut i, "--data")?)),
            "--matchup" => {
                matchup_path = Some(PathBuf::from(take_flag_value(args, &mut i, "--matchup")?))
            }
            "--out" => out_path = Some(PathBuf::from(take_flag_value(args, &mut i, "--out")?)),
            other => return Err(format!("unknown option `{other}` for `replay`")),
        }
        i += 1;
    }

    let data_dir = data_dir.ok_or_else(|| "missing required `--data <dir>`".to_string())?;
    let matchup_path =
        matchup_path.ok_or_else(|| "missing required `--matchup <file>`".to_string())?;
    let out_path = out_path.ok_or_else(|| "missing required `--out <replay.json>`".to_string())?;

    let compiler = SeasonCompiler::from_dir(&data_dir).map_err(|e| e.to_string())?;
    let matchup = MatchupFile::load_from_file(&matchup_path).map_err(|e| e.to_string())?;
    let compiled = compiler
        .compile_matchup(&matchup)
        .map_err(|e| e.to_string())?;
    let (outcome, replay) = simulate_with_replay(&compiled).map_err(|e| e.to_string())?;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output directory: {e}"))?;
        }
    }
    let json = serde_json::to_string_pretty(&replay)
        .map_err(|e| format!("failed to serialize replay JSON: {e}"))?;
    fs::write(&out_path, json).map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;

    println!(
        "[OK] Replay written to {} | winner={:?} duration={:.2}s surviving=[{}, {}] frames={} events={} hash={}",
        out_path.display(),
        outcome.winner,
        outcome.duration_sec,
        outcome.surviving_non_summon_count[0],
        outcome.surviving_non_summon_count[1],
        replay.frames.len(),
        replay.events.len(),
        replay.outcome.outcome_hash
    );
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut data_dir: Option<PathBuf> = None;
    let mut matchup_path: Option<PathBuf> = None;
    let mut runs: u64 = 1_000;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_dir = Some(PathBuf::from(take_flag_value(args, &mut i, "--data")?)),
            "--matchup" => {
                matchup_path = Some(PathBuf::from(take_flag_value(args, &mut i, "--matchup")?))
            }
            "--runs" => {
                let raw = take_flag_value(args, &mut i, "--runs")?;
                runs = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid `--runs` integer `{raw}`"))?;
                if runs == 0 {
                    return Err("`--runs` must be >= 1".to_string());
                }
            }
            other => return Err(format!("unknown option `{other}` for `bench`")),
        }
        i += 1;
    }

    let data_dir = data_dir.ok_or_else(|| "missing required `--data <dir>`".to_string())?;
    let matchup_path =
        matchup_path.ok_or_else(|| "missing required `--matchup <file>`".to_string())?;

    let compiler = SeasonCompiler::from_dir(&data_dir).map_err(|e| e.to_string())?;
    let matchup = MatchupFile::load_from_file(&matchup_path).map_err(|e| e.to_string())?;
    let compiled = compiler
        .compile_matchup(&matchup)
        .map_err(|e| e.to_string())?;

    let mut blue_wins = 0u64;
    let mut red_wins = 0u64;
    let mut draws = 0u64;
    let mut total_duration = 0.0_f64;
    let mut aggregate_hash = 0u64;

    let start = Instant::now();
    for run_idx in 0..runs {
        let mut snap = compiled.snapshot.clone();
        snap.match_seed = compiled.seed.wrapping_add(run_idx);
        let outcome = run_combat(&mut snap, &compiled.registry, &compiled.config, None)
            .map_err(|e| format!("simulation error on run {run_idx}: {e}"))?;
        match outcome.winner {
            CombatWinner::Blue => blue_wins += 1,
            CombatWinner::Red => red_wins += 1,
            CombatWinner::Draw => draws += 1,
        }
        total_duration += outcome.duration_sec as f64;
        aggregate_hash ^= outcome_hash(&outcome);
    }
    let elapsed = start.elapsed().as_secs_f64().max(1e-9);
    let cps = (runs as f64) / elapsed;

    println!(
        "[BENCH] runs={} elapsed={:.4}s throughput={:.1} combats/sec | Blue={} ({:.1}%) Red={} ({:.1}%) Draw={} ({:.1}%) | avg_dur={:.2}s agg_hash=0x{:016x}",
        runs,
        elapsed,
        cps,
        blue_wins,
        (blue_wins as f64 / runs as f64) * 100.0,
        red_wins,
        (red_wins as f64 / runs as f64) * 100.0,
        draws,
        (draws as f64 / runs as f64) * 100.0,
        total_duration / (runs as f64),
        aggregate_hash
    );

    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let result = match args[0].as_str() {
        "validate" => cmd_validate(&args[1..]),
        "replay" => cmd_replay(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        other => {
            print_usage();
            Err(format!("unknown subcommand `{other}`"))
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
