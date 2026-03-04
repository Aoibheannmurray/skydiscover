// DO NOT CHANGE THESE IMPORTS
use crate::challenge::{Challenge, Solution};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use rand::seq::SliceRandom;
use std::cmp::Ordering;
use std::collections::HashMap;

pub fn help() {
    println!("FJSP Solver using Earliest Finish Time (EFT) Greedy initialization and Simulated Annealing with a sequence-based representation and efficient decoding.");
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    // EVOLVE-BLOCK-START
    use std::time::Instant;

    let start_time = Instant::now();
    let time_limit_ms = 1800;

    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    if num_jobs == 0 {
        let _ = save_solution(&Solution { job_schedule: Vec::new() })?;
        return Ok(());
    }

    // --- Preprocessing: Flattened Data Structures for Performance ---
    let mut job_products = Vec::with_capacity(num_jobs);
    for (p_id, &count) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..count {
            job_products.push(p_id);
        }
    }

    let mut total_ops = 0;
    let mut actual_max_m = 0;
    for p_ops in &challenge.product_processing_times {
        for op_map in p_ops {
            for &m_id in op_map.keys() {
                if m_id > actual_max_m { actual_max_m = m_id; }
            }
        }
    }
    let m_ready_len = (actual_max_m + 1).max(num_machines);

    let mut op_machine_options_m = Vec::new();
    let mut op_machine_options_t = Vec::new();
    let mut op_machine_ranges = Vec::new();
    let mut job_op_indices = Vec::with_capacity(num_jobs);
    let mut ops_per_job = Vec::with_capacity(num_jobs);

    for j in 0..num_jobs {
        let p_id = job_products[j];
        let p_ops = &challenge.product_processing_times[p_id];
        let start_op = op_machine_ranges.len();
        ops_per_job.push(p_ops.len());

        for op_map in p_ops {
            let start_m = op_machine_options_m.len();
            let mut eligible: Vec<(u16, u32)> = op_map.iter().map(|(&m, &t)| (m as u16, t)).collect();
            eligible.sort_unstable_by_key(|k| k.1); // Sort by time for greedy bias
            for (m, t) in eligible {
                op_machine_options_m.push(m);
                op_machine_options_t.push(t);
            }
            let end_m = op_machine_options_m.len();
            op_machine_ranges.push((start_m, end_m));
            total_ops += 1;
        }
        let end_op = op_machine_ranges.len();
        job_op_indices.push((start_op, end_op));
    }

    if total_ops == 0 {
        let _ = save_solution(&Solution { job_schedule: vec![Vec::new(); num_jobs] })?;
        return Ok(());
    }

    let mut rng = SmallRng::from_seed(challenge.seed);

    // --- Initialization: Earliest Finish Time (EFT) Greedy ---
    let (mut best_seq, mut best_assigns) = {
        let mut j_next = vec![0usize; num_jobs];
        let mut j_ready = vec![0u32; num_jobs];
        let mut m_ready = vec![0u32; m_ready_len];
        let mut sequence = Vec::with_capacity(total_ops);
        let mut assignments = vec![0u16; total_ops];

        for _ in 0..total_ops {
            let mut best_finish = u32::MAX;
            let mut best_job = 0;
            let mut best_m_local_idx = 0;

            for j in 0..num_jobs {
                let op_idx = j_next[j];
                if op_idx >= ops_per_job[j] { continue; }

                let g_idx = job_op_indices[j].0 + op_idx;
                let (start_m, end_m) = op_machine_ranges[g_idx];
                
                for (m_local_idx, m_idx_in_flat) in (start_m..end_m).enumerate() {
                    let m_id = op_machine_options_m[m_idx_in_flat] as usize;
                    let dur = op_machine_options_t[m_idx_in_flat];
                    let finish = j_ready[j].max(m_ready[m_id]) + dur;
                    if finish < best_finish {
                        best_finish = finish;
                        best_job = j;
                        best_m_local_idx = m_local_idx;
                    }
                }
            }
            
            let g_idx = job_op_indices[best_job].0 + j_next[best_job];
            let (start_m, _) = op_machine_ranges[g_idx];
            let m_id = op_machine_options_m[start_m + best_m_local_idx] as usize;
            
            sequence.push(best_job as u16);
            assignments[g_idx] = best_m_local_idx as u16;
            
            j_ready[best_job] = best_finish;
            m_ready[m_id] = best_finish;
            j_next[best_job] += 1;
        }
        (sequence, assignments)
    };

    // --- Efficient Evaluation & Decoding ---
    let mut b_jn = vec![0usize; num_jobs];
    let mut b_jr = vec![0u32; num_jobs];
    let mut b_mr = vec![0u32; m_ready_len];

    let mut evaluate = |seq: &[u16], assigns: &[u16], jn: &mut [usize], jr: &mut [u32], mr: &mut [u32]| -> u32 {
        jn.fill(0);
        jr.fill(0);
        mr.fill(0);
        let mut max_f = 0;
        for &job_id in seq {
            let j = job_id as usize;
            let op_idx = jn[j];
            let g_idx = job_op_indices[j].0 + op_idx;
            let m_choice = assigns[g_idx] as usize;
            let m_idx_in_flat = op_machine_ranges[g_idx].0 + m_choice;
            let m_id = op_machine_options_m[m_idx_in_flat] as usize;
            let dur = op_machine_options_t[m_idx_in_flat];
            let start = jr[j].max(mr[m_id]);
            let end = start + dur;
            jr[j] = end;
            mr[m_id] = end;
            jn[j] = op_idx + 1;
            if end > max_f { max_f = end; }
        }
        max_f
    };

    let decode_to_solution = |seq: &[u16], assigns: &[u16]| -> Solution {
        let mut jn = vec![0usize; num_jobs];
        let mut jr = vec![0u32; num_jobs];
        let mut mr = vec![0u32; m_ready_len];
        let mut sched = vec![Vec::new(); num_jobs];
        for &job_id in seq {
            let j = job_id as usize;
            let op_idx = jn[j];
            let g_idx = job_op_indices[j].0 + op_idx;
            let m_choice = assigns[g_idx] as usize;
            let m_idx_in_flat = op_machine_ranges[g_idx].0 + m_choice;
            let m_id = op_machine_options_m[m_idx_in_flat] as usize;
            let dur = op_machine_options_t[m_idx_in_flat];
            let start = jr[j].max(mr[m_id]);
            sched[j].push((m_id, start));
            let end = start + dur;
            jr[j] = end;
            mr[m_id] = end;
            jn[j] = op_idx + 1;
        }
        Solution { job_schedule: sched }
    };

    let mut best_makespan = evaluate(&best_seq, &best_assigns, &mut b_jn, &mut b_jr, &mut b_mr);
    save_solution(&decode_to_solution(&best_seq, &best_assigns))?;

    // --- Simulated Annealing Search ---
    let mut current_seq = best_seq.clone();
    let mut current_assigns = best_assigns.clone();
    let mut current_makespan = best_makespan;

    let initial_temp = (best_makespan as f64) * 0.05;
    let mut temp = initial_temp;

    while start_time.elapsed().as_millis() < time_limit_ms as u128 {
        for _ in 0..250 {
            let move_type = rng.gen::<f64>();
            let mut undo_swap = None;
            let mut undo_shift = None;
            let mut undo_assign = None;

            if move_type < 0.3 { // Sequence Swap
                let i1 = rng.gen_range(0..total_ops);
                let i2 = rng.gen_range(0..total_ops);
                if i1 != i2 {
                    current_seq.swap(i1, i2);
                    undo_swap = Some((i1, i2));
                } else { continue; }
            } else if move_type < 0.6 { // Sequence Shift
                let i1 = rng.gen_range(0..total_ops);
                let i2 = rng.gen_range(0..total_ops);
                if i1 != i2 {
                    let val = current_seq.remove(i1);
                    current_seq.insert(i2, val);
                    undo_shift = Some((i2, i1));
                } else { continue; }
            } else { // Machine Assignment Change
                let g_idx = rng.gen_range(0..total_ops);
                let (start, end) = op_machine_ranges[g_idx];
                let num_eligible = end - start;
                if num_eligible > 1 {
                    let old_m_idx = current_assigns[g_idx];
                    let mut new_m_idx = rng.gen_range(0..num_eligible as u16);
                    if new_m_idx == old_m_idx { new_m_idx = (new_m_idx + 1) % num_eligible as u16; }
                    current_assigns[g_idx] = new_m_idx;
                    undo_assign = Some((g_idx, old_m_idx));
                } else { continue; }
            }

            let new_makespan = evaluate(&current_seq, &current_assigns, &mut b_jn, &mut b_jr, &mut b_mr);
            let delta = new_makespan as i64 - current_makespan as i64;

            if delta <= 0 || (temp > 1e-6 && rng.gen::<f64>() < (-(delta as f64) / temp).exp()) {
                current_makespan = new_makespan;
                if current_makespan < best_makespan {
                    best_makespan = current_makespan;
                    best_seq = current_seq.clone();
                    best_assigns = current_assigns.clone();
                    save_solution(&decode_to_solution(&best_seq, &best_assigns))?;
                }
            } else {
                if let Some((i1, i2)) = undo_swap {
                    current_seq.swap(i1, i2);
                } else if let Some((curr_p, orig_p)) = undo_shift {
                    let val = current_seq.remove(curr_p);
                    current_seq.insert(orig_p, val);
                } else if let Some((idx, old)) = undo_assign {
                    current_assigns[idx] = old;
                }
            }
        }
        let progress = (start_time.elapsed().as_millis() as f64 / time_limit_ms as f64).min(1.0);
        temp = initial_temp * (1.0 - progress);
    }

    Ok(())
    // EVOLVE-BLOCK-END
}