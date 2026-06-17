use anyhow::{Result, anyhow};
use clap::{Command, arg};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::{Map, Value};
use std::{collections::HashMap, fs, path::PathBuf, sync::Arc};
use std::sync::atomic::{AtomicU32, Ordering};
extern crate rustc_demangle;

mod challenge;
use challenge::*;
mod algorithm;
use algorithm::solve_challenge;

// ---------------------------------------------------------------------------
// pprof: ProfilerGuard is !Send (contains PhantomData<*mut ()>) but the
// underlying profiler state is thread-safe (RwLock/atomics). We need to move
// it into a timer thread, so we wrap it with an explicit unsafe Send impl.
// ---------------------------------------------------------------------------

fn cli() -> Command {
    Command::new("knapsack-runner")
        .about("Executes a knapsack algorithm on a single challenge instance")
        .arg_required_else_help(true)
        .subcommand(
            Command::new("solve")
                .arg(
                    arg!(<TRACK_ID> "Track ID for generating challenge instance")
                        .value_parser(clap::value_parser!(String)),
                )
                .arg(
                    arg!(<SEED> "Seed for generating challenge instance")
                        .value_parser(clap::value_parser!(u64)),
                )
                .arg(
                    arg!(<SOLUTION_FILE> "Path for algorithm to save solution as json file")
                        .value_parser(clap::value_parser!(PathBuf)),
                )
                .arg(
                    arg!(--hyperparameters [HYPERPARAMETERS] "Hyperparameters json string")
                        .value_parser(clap::value_parser!(String)),
                )
                .arg(
                    arg!(--"solution-log" [SOLUTION_LOG]
                        "Path to write solution timeline (JSONL); snapshots saved alongside")
                        .value_parser(clap::value_parser!(PathBuf)),
                )
                .arg(
                    arg!(--"profile-output" [PROFILE_OUTPUT]
                        "Path to write CPU profile text report (requires --profile-time)")
                        .value_parser(clap::value_parser!(PathBuf)),
                )
                .arg(
                    arg!(--"profile-time" [PROFILE_TIME]
                        "Seconds to run before writing CPU profile and self-terminating")
                        .value_parser(clap::value_parser!(u64)),
                ),
        )
        .subcommand(
            Command::new("eval")
                .arg(
                    arg!(<TRACK_ID> "Track ID for generating challenge instance")
                        .value_parser(clap::value_parser!(String)),
                )
                .arg(
                    arg!(<SEED> "Seed for generating challenge instance")
                        .value_parser(clap::value_parser!(u64)),
                )
                .arg(
                    arg!(<SOLUTION_FILE> "Path to a solution json file")
                        .value_parser(clap::value_parser!(PathBuf)),
                ),
        )
}

fn format_cpu_profile(report: &pprof::Report, elapsed_secs: f64) -> String {
    let mut flat: HashMap<String, isize> = HashMap::new();
    let mut total_samples: isize = 0;

    for (frames, count) in &report.data {
        total_samples += count;
        // Flat profile: attribute sample to the innermost (currently executing) frame.
        if let Some(stack) = frames.frames.first() {
            if let Some(frame) = stack.first() {
                let raw = frame.name.as_deref()
                    .and_then(|b| std::str::from_utf8(b).ok())
                    .unwrap_or("<unknown>");
                let short = shorten_symbol(raw);
                *flat.entry(short).or_insert(0) += count;
            }
        }
    }

    if total_samples == 0 {
        return format!(
            "CPU Profile ({:.1}s run): no samples captured.\n",
            elapsed_secs
        );
    }

    let mut sorted: Vec<(String, isize)> = flat.into_iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(&a.1));

    let mut out = format!(
        "CPU Profile ({:.1}s, {} samples @ 200 Hz)\n",
        elapsed_secs, total_samples
    );
    out.push_str("Top functions by self CPU time:\n");
    out.push_str(&format!("  {:>6}  Function\n", "%CPU"));
    out.push_str(&format!("  {:>6}  --------\n", "------"));

    for (name, count) in sorted.iter().take(20) {
        let pct = *count as f64 / total_samples as f64 * 100.0;
        out.push_str(&format!("  {:>5.1}%  {}\n", pct, name));
    }

    out
}

/// Demangle and shorten a symbol name for display.
///
/// 1. Runs rustc-demangle to convert Itanium/v0 mangled names to human-readable form.
/// 2. Strips trailing hash suffixes (::h<hex>).
/// 3. Keeps the last 3 path components so names fit on one line.
fn shorten_symbol(name: &str) -> String {
    // Demangle Rust symbols (handles both legacy _ZN and v0 _R mangling).
    let demangled = rustc_demangle::demangle(name).to_string();
    let s: &str = &demangled;

    // Strip trailing hash suffix ::h<16 hex chars>
    let trimmed = if let Some(idx) = s.rfind("::h") {
        let suffix = &s[idx + 3..];
        if suffix.len() >= 8 && suffix.chars().all(|c| c.is_ascii_hexdigit()) {
            &s[..idx]
        } else {
            s
        }
    } else {
        s
    };

    // Keep only the last 3 components to avoid very long names.
    let parts: Vec<&str> = trimmed.split("::").collect();
    if parts.len() > 3 {
        parts[parts.len() - 3..].join("::")
    } else {
        trimmed.to_string()
    }
}

fn main() {
    let matches = cli().get_matches();

    if let Err(e) = (|| -> Result<()> {
        match matches.subcommand() {
            Some((cmd, sub_m)) => {
                let track_id = sub_m.get_one::<String>("TRACK_ID").unwrap();
                let track = serde_json::from_str(&format!("\"{}\"", track_id))
                    .map_err(|e| anyhow!("Failed to parse track_id: {:?}", e))?;
                let mut rng = StdRng::seed_from_u64(*sub_m.get_one::<u64>("SEED").unwrap());

                let challenge = Challenge::generate_instance(&rng.r#gen(), &track)
                    .map_err(|e| anyhow!("Failed to generate challenge: {:?}", e))?;
                match cmd {
                    "solve" => {
                        let hyperparameters: Option<Map<String, Value>> =
                            match sub_m.get_one::<String>("hyperparameters") {
                                Some(hp_str) => {
                                    Some(serde_json::from_str(hp_str).map_err(|e| {
                                        anyhow!("Invalid JSON hyperparameters: {:?}", e)
                                    })?)
                                }
                                None => None,
                            };

                        // Use owned data so the closure can be Send if needed.
                        let solution_file_path: PathBuf =
                            sub_m.get_one::<PathBuf>("SOLUTION_FILE").unwrap().clone();
                        let solution_log: Option<PathBuf> =
                            sub_m.get_one::<PathBuf>("solution-log").cloned();
                        let profile_output: Option<PathBuf> =
                            sub_m.get_one::<PathBuf>("profile-output").cloned();
                        let profile_time: Option<u64> =
                            sub_m.get_one::<u64>("profile-time").cloned();

                        let save_count = Arc::new(AtomicU32::new(0));
                        let start = std::time::Instant::now();

                        // Clone Arc refs for the closure.
                        let sc = save_count.clone();
                        let sfp = solution_file_path.clone();
                        let sl = solution_log.clone();

                        let save_solution_fn = move |solution: &Solution| -> Result<()> {
                            let idx = sc.fetch_add(1, Ordering::SeqCst);
                            let elapsed_ms = start.elapsed().as_millis() as u64;

                            fs::write(&sfp, serde_json::to_string(solution)?)?;

                            if let Some(ref log_path) = sl {
                                let snapshot_dir = log_path
                                    .parent()
                                    .unwrap_or(std::path::Path::new("."));
                                let snapshot_name =
                                    format!("snapshot_{:04}.json", idx);
                                let snapshot_path =
                                    snapshot_dir.join(&snapshot_name);
                                fs::write(
                                    &snapshot_path,
                                    serde_json::to_string(solution)?,
                                )?;

                                let entry = serde_json::json!({
                                    "save_index": idx,
                                    "elapsed_ms": elapsed_ms,
                                    "snapshot_file": snapshot_name,
                                });

                                use std::io::Write as _;
                                let mut file = std::fs::OpenOptions::new()
                                    .create(true)
                                    .append(true)
                                    .open(log_path)?;
                                writeln!(file, "{}", entry)?;
                            }

                            Ok(())
                        };

                        // Profile mode: --profile-time causes a timer thread to
                        // write the CPU profile after N seconds and call process::exit.
                        // The algorithm runs in the main thread until the timer fires.
                        if let (Some(secs), Some(out_path)) =
                            (profile_time, profile_output.clone())
                        {
                            let guard = match pprof::ProfilerGuardBuilder::default()
                                .frequency(200)
                                .build()
                            {
                                Ok(g) => g,
                                Err(e) => {
                                    eprintln!(
                                        "Warning: profiler start failed: {:?}",
                                        e
                                    );
                                    // Fall through to non-profile solve.
                                    let _ = std::panic::catch_unwind(|| {
                                        solve_challenge(
                                            &challenge,
                                            &save_solution_fn,
                                            &hyperparameters,
                                        )
                                    });
                                    println!(
                                        "Time: {:?}",
                                        start.elapsed().as_secs_f64()
                                    );
                                    return Ok(());
                                }
                            };

                            let (tx, rx) = std::sync::mpsc::channel::<()>();

                            // Run algorithm in a scoped thread so we can enforce
                            // the deadline from the main thread without trusting
                            // the algorithm to self-terminate.
                            std::thread::scope(|s| {
                                s.spawn(|| {
                                    let _ = std::panic::catch_unwind(|| {
                                        solve_challenge(
                                            &challenge,
                                            &save_solution_fn,
                                            &hyperparameters,
                                        )
                                    });
                                    let _ = tx.send(());
                                });

                                // Block until algorithm finishes or deadline fires.
                                let timed_out = matches!(
                                    rx.recv_timeout(
                                        std::time::Duration::from_secs(secs)
                                    ),
                                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                                );

                                let elapsed = start.elapsed().as_secs_f64();

                                // Profile covers however long the algorithm ran.
                                match guard.report().build() {
                                    Ok(report) => {
                                        let text = format_cpu_profile(
                                            &report,
                                            elapsed,
                                        );
                                        if let Err(e) = fs::write(&out_path, &text)
                                        {
                                            eprintln!(
                                                "Warning: failed to write profile: {:?}",
                                                e
                                            );
                                        }
                                    }
                                    Err(e) => eprintln!(
                                        "Warning: profile report failed: {:?}",
                                        e
                                    ),
                                }

                                println!("Time: {:?}", elapsed);

                                if timed_out {
                                    // Algorithm thread is still running; terminate
                                    // the whole process to stop it.
                                    std::process::exit(0);
                                }
                                // Algorithm finished naturally — scope joins thread.
                            });

                            return Ok(());
                        }

                        // Normal solve (no profile-time).
                        std::panic::catch_unwind(|| {
                            solve_challenge(
                                &challenge,
                                &save_solution_fn,
                                &hyperparameters,
                            )
                        })
                        .map_err(|e| {
                            anyhow!("Panic during solve_challenge: {:?}", e)
                        })??;

                        println!("Time: {:?}", start.elapsed().as_secs_f64());
                        Ok(())
                    }
                    "eval" => {
                        let solution_file = sub_m.get_one::<PathBuf>("SOLUTION_FILE").unwrap();
                        let solution_str = fs::read_to_string(&solution_file).map_err(|e| {
                            anyhow!(
                                "Failed to read solution file {}: {:?}",
                                solution_file.display(),
                                e
                            )
                        })?;
                        let solution =
                            serde_json::from_str::<Solution>(&solution_str).map_err(|e| {
                                anyhow!(
                                    "Failed to parse solution file {}: {:?}",
                                    solution_file.display(),
                                    e
                                )
                            })?;
                        let quality = challenge
                            .evaluate_solution(&solution)
                            .map_err(|e| anyhow!("Failed to evaluate solution: {:?}", e))?;
                        println!("Quality: {}", quality);
                        Ok(())
                    }
                    _ => Err(anyhow!("Unknown command")),
                }
            }
            _ => Err(anyhow!("Invalid subcommand")),
        }
    })() {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}
