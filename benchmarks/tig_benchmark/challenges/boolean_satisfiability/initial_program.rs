// DO NOT CHANGE THESE IMPORTS
use crate::challenge::{Challenge, Solution};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use rand::{rngs::SmallRng, Rng, SeedableRng, rngs::StdRng};
use std::collections::HashSet;



pub fn help() {
    println!("Simple WalkSAT: pick unsatisfied clause, then with probability p flip random var, else flip var that minimizes breaks.");
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    // EVOLVE-BLOCK-START
    // Save initial solution
    let _ = save_solution(&Solution {
        variables: vec![false; challenge.num_variables],
    });
    /// Returns true if the assignment satisfies all clauses.
    fn satisfies(variables: &[bool], clauses: &[Vec<i32>]) -> bool {
        clauses.iter().all(|clause| {
            clause.iter().any(|&literal| {
                let var_idx = literal.abs() as usize - 1;
                let var_value = variables[var_idx];
                (literal > 0 && var_value) || (literal < 0 && !var_value)
            })
        })
    }

    /// True iff this literal is true under the assignment.
    fn literal_true(literal: i32, variables: &[bool]) -> bool {
        let var_idx = literal.abs() as usize - 1;
        (literal > 0 && variables[var_idx]) || (literal < 0 && !variables[var_idx])
    }

    /// Number of clauses that would become unsatisfied if we flip variable var_idx.
    fn break_count(variables: &[bool], clauses: &[Vec<i32>], var_idx: usize) -> usize {
        let literal_current = if variables[var_idx] {
            (var_idx + 1) as i32
        } else {
            -((var_idx + 1) as i32)
        };
        let mut breaks = 0;
        for clause in clauses.iter() {
            if !clause.iter().any(|&l| literal_true(l, variables)) {
                continue; // clause already unsatisfied, flipping doesn't break it
            }
            if !clause.contains(&literal_current) {
                continue; // clause doesn't depend on this literal
            }
            // Clause is satisfied and contains literal_current. Is it satisfied only by this literal?
            let other_true = clause
                .iter()
                .any(|&l| l != literal_current && literal_true(l, variables));
            if !other_true {
                breaks += 1;
            }
        }
        breaks
    }
    let mut rng =
        StdRng::seed_from_u64(u64::from_le_bytes(challenge.seed[..8].try_into().unwrap()));

    let n = challenge.num_variables;
    let clauses = &challenge.clauses;
    const WALK_PROB: f64 = 0.5;   // probability of random flip (vs greedy)
    const MAX_FLIPS: usize = 500_000;
    const RESTARTS: usize = 10;

    for _restart in 0..RESTARTS {
        // Random initial assignment
        let mut variables: Vec<bool> = (0..n).map(|_| rng.gen_bool(0.5)).collect();

        for _step in 0..MAX_FLIPS {
            if satisfies(&variables, clauses) {
                save_solution(&Solution {
                    variables: variables.clone(),
                })?;
                break;
            }

            // Unsatisfied clause indices
            let unsat: Vec<usize> = clauses
                .iter()
                .enumerate()
                .filter(|(_, clause)| {
                    !clause
                        .iter()
                        .any(|&l| literal_true(l, &variables))
                })
                .map(|(i, _)| i)
                .collect();

            if unsat.is_empty() {
                break;
            }

            let c_idx = unsat[rng.gen_range(0..unsat.len())];
            let clause = &clauses[c_idx];

            let flip_var = if rng.gen::<f64>() < WALK_PROB {
                // Random flip: pick random variable in this clause
                let lit = clause[rng.gen_range(0..clause.len())];
                lit.abs() as usize - 1
            } else {
                // Greedy: flip variable in this clause that minimizes break count
                let mut best_breaks = usize::MAX;
                let mut best_vars = Vec::new();
                for &literal in clause.iter() {
                    let var_idx = literal.abs() as usize - 1;
                    let b = break_count(&variables, clauses, var_idx);
                    if b < best_breaks {
                        best_breaks = b;
                        best_vars.clear();
                        best_vars.push(var_idx);
                    } else if b == best_breaks {
                        best_vars.push(var_idx);
                    }
                }
                best_vars[rng.gen_range(0..best_vars.len())]
            };

            variables[flip_var] = !variables[flip_var];
        }
    }

    // EVOLVE-BLOCK-END

    Ok(())
}
