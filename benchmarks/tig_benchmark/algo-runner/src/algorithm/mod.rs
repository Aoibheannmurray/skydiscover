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
    // Print help information about your algorithm here. It will be invoked with `help_algorithm` script
    println!("");
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    // EVOLVE-BLOCK-START    

    
    const DEFAULT_EFFORT: usize = 6;
    const WORK_MIN_WEIGHT: f64 = 0.3;
    
    /// Average processing time over eligible machines for an operation.
    /// Falls back to 0.0 if the operation has no eligible machines (should not happen in valid instances).
    fn average_processing_time(operation: &HashMap<usize, u32>) -> f64 {
        if operation.is_empty() {
            return 0.0;
        }
        let sum: u32 = operation.values().sum();
        sum as f64 / operation.len() as f64
    }
    
    /// Minimum processing time over eligible machines for an operation.
    fn min_processing_time(operation: &HashMap<usize, u32>) -> f64 {
        operation.values().copied().min().unwrap_or(0) as f64
    }
    
    /// Compute the earliest possible completion time for this operation across all eligible machines,
    /// given the current global time and each machine's availability.
    fn earliest_end_time(
        time: u32,
        machine_available_time: &[u32],
        operation: &HashMap<usize, u32>,
    ) -> u32 {
        let mut earliest_end = u32::MAX;
        for (&machine_id, &proc_time) in operation.iter() {
            let start = time.max(machine_available_time[machine_id]);
            let end = start + proc_time;
            if end < earliest_end {
                earliest_end = end;
            }
        }
        earliest_end
    }
    
    #[derive(Clone, Copy)]
    enum DispatchRule {
        MostWorkRemaining,
        MostOpsRemaining,
        LeastFlexibility,
        ShortestProcTime,
        LongestProcTime,
    }
    
    #[derive(Clone, Copy)]
    struct Candidate {
        job: usize,
        priority: f64,
        machine_end: u32,
        proc_time: u32,
        flexibility: usize,
        earliest_end: u32,
        delta_end: u32,
    }
    
    struct ScheduleResult {
        job_schedule: Vec<Vec<(usize, u32)>>,
        makespan: u32,
    }
    
    struct RestartResult {
        makespan: u32,
        rule: DispatchRule,
        random_top_k: usize,
        seed: u64,
    }
    
    /// Dominance comparator between two machine/job assignment candidates.
    /// Orders by:
    /// - higher priority
    /// - smaller deviation from global earliest end (delta_end)
    /// - smaller machine_end
    /// - shorter proc_time
    /// - less flexibility (to protect scarce options)
    /// - lower job id (stable)
    fn better_candidate(candidate: &Candidate, best: &Candidate, eps: f64) -> bool {
        if candidate.priority > best.priority + eps {
            return true;
        }
        if (candidate.priority - best.priority).abs() <= eps {
            if candidate.delta_end < best.delta_end {
                return true;
            }
            if candidate.delta_end == best.delta_end {
                if candidate.machine_end < best.machine_end {
                    return true;
                }
                if candidate.machine_end == best.machine_end {
                    if candidate.proc_time < best.proc_time {
                        return true;
                    }
                    if candidate.proc_time == best.proc_time {
                        if candidate.flexibility < best.flexibility {
                            return true;
                        }
                        if candidate.flexibility == best.flexibility && candidate.job < best.job {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
    
    /// Core constructive scheduler using a specified dispatch rule.
    /// At each time, for each available machine, it selects among all ready operations eligible on that machine.
    /// Candidate selection balances:
    /// - global priority (rule-driven),
    /// - closeness to globally earliest completion (delta_end),
    /// - and early completion on the current machine.
    /// To keep performance, candidates whose completion on the current machine deviates too far from the global best
    /// (delta_end > proc_time/4 + 3) are filtered out.
    fn run_dispatch_rule(
        challenge: &Challenge,
        job_products: &[usize],
        product_work_times: &[Vec<f64>],
        job_ops_len: &[usize],
        job_total_work: &[f64],
        rule: DispatchRule,
        random_top_k: Option<usize>,
        rng: Option<&mut SmallRng>,
    ) -> Result<ScheduleResult> {
        let num_jobs = challenge.num_jobs;
        let num_machines = challenge.num_machines;
    
        let mut job_next_op_idx = vec![0usize; num_jobs];
        let mut job_ready_time = vec![0u32; num_jobs];
        let mut machine_available_time = vec![0u32; num_machines];
        let mut job_schedule = job_ops_len
            .iter()
            .map(|&ops_len| Vec::with_capacity(ops_len))
            .collect::<Vec<_>>();
        let mut job_remaining_work = job_total_work.to_vec();
    
        let mut remaining_ops = job_ops_len.iter().sum::<usize>();
        let mut time = 0u32;
        let eps = 1e-9_f64;
        let random_top_k = random_top_k.unwrap_or(0);
        let mut rng = rng;
        let use_random = random_top_k > 1 && rng.is_some();
    
        while remaining_ops > 0 {
            let mut available_machines = (0..num_machines)
                .filter(|&m| machine_available_time[m] <= time)
                .collect::<Vec<usize>>();
            available_machines.sort_unstable();
            if use_random {
                available_machines.shuffle(rng.as_mut().unwrap());
            }
    
            let mut scheduled_any = false;
            for &machine in available_machines.iter() {
                let mut best_candidate: Option<Candidate> = None;
    
                if use_random {
                    let mut candidates: Vec<Candidate> = Vec::new();
    
                    for job in 0..num_jobs {
                        if job_next_op_idx[job] >= job_ops_len[job] {
                            continue;
                        }
                        if job_ready_time[job] > time {
                            continue;
                        }
    
                        let product = job_products[job];
                        let op_idx = job_next_op_idx[job];
                        let op_times = &challenge.product_processing_times[product][op_idx];
                        let proc_time = match op_times.get(&machine) {
                            Some(&value) => value,
                            None => continue,
                        };
    
                        let machine_end = time.max(machine_available_time[machine]) + proc_time;
                        let earliest_end = earliest_end_time(time, &machine_available_time, op_times);
                        let delta_end = machine_end.saturating_sub(earliest_end);
                        // Filter out assignments too far from the global best option for this op
                        let slack_allow = proc_time / 4 + 3;
                        if delta_end > slack_allow {
                            continue;
                        }
    
                        let flexibility = op_times.len();
                        let priority = match rule {
                            DispatchRule::MostWorkRemaining => job_remaining_work[job],
                            DispatchRule::MostOpsRemaining => {
                                (job_ops_len[job] - job_next_op_idx[job]) as f64
                            }
                            DispatchRule::LeastFlexibility => -(flexibility as f64),
                            DispatchRule::ShortestProcTime => -(proc_time as f64),
                            DispatchRule::LongestProcTime => proc_time as f64,
                        };
    
                        candidates.push(Candidate {
                            job,
                            priority,
                            machine_end,
                            proc_time,
                            flexibility,
                            earliest_end,
                            delta_end,
                        });
                    }
    
                    if !candidates.is_empty() {
                        candidates.sort_by(|a, b| {
                            let ord = b
                                .priority
                                .partial_cmp(&a.priority)
                                .unwrap_or(Ordering::Equal);
                            if ord != Ordering::Equal {
                                return ord;
                            }
                            let ord = a.delta_end.cmp(&b.delta_end);
                            if ord != Ordering::Equal {
                                return ord;
                            }
                            let ord = a.machine_end.cmp(&b.machine_end);
                            if ord != Ordering::Equal {
                                return ord;
                            }
                            let ord = a.proc_time.cmp(&b.proc_time);
                            if ord != Ordering::Equal {
                                return ord;
                            }
                            let ord = a.flexibility.cmp(&b.flexibility);
                            if ord != Ordering::Equal {
                                return ord;
                            }
                            a.job.cmp(&b.job)
                        });
                        let k = random_top_k.min(candidates.len());
                        let pick = rng.as_mut().unwrap().gen_range(0..k);
                        best_candidate = Some(candidates[pick]);
                    }
                } else {
                    for job in 0..num_jobs {
                        if job_next_op_idx[job] >= job_ops_len[job] {
                            continue;
                        }
                        if job_ready_time[job] > time {
                            continue;
                        }
    
                        let product = job_products[job];
                        let op_idx = job_next_op_idx[job];
                        let op_times = &challenge.product_processing_times[product][op_idx];
                        let proc_time = match op_times.get(&machine) {
                            Some(&value) => value,
                            None => continue,
                        };
    
                        let machine_end = time.max(machine_available_time[machine]) + proc_time;
                        let earliest_end = earliest_end_time(time, &machine_available_time, op_times);
                        let delta_end = machine_end.saturating_sub(earliest_end);
                        // Filter out assignments too far from the global best option for this op
                        let slack_allow = proc_time / 4 + 3;
                        if delta_end > slack_allow {
                            continue;
                        }
    
                        let flexibility = op_times.len();
                        let priority = match rule {
                            DispatchRule::MostWorkRemaining => job_remaining_work[job],
                            DispatchRule::MostOpsRemaining => {
                                (job_ops_len[job] - job_next_op_idx[job]) as f64
                            }
                            DispatchRule::LeastFlexibility => -(flexibility as f64),
                            DispatchRule::ShortestProcTime => -(proc_time as f64),
                            DispatchRule::LongestProcTime => proc_time as f64,
                        };
    
                        let candidate = Candidate {
                            job,
                            priority,
                            machine_end,
                            proc_time,
                            flexibility,
                            earliest_end,
                            delta_end,
                        };
    
                        if best_candidate
                            .as_ref()
                            .map_or(true, |best| better_candidate(&candidate, best, eps))
                        {
                            best_candidate = Some(candidate);
                        }
                    }
                }
    
                if let Some(candidate) = best_candidate {
                    let job = candidate.job;
                    let product = job_products[job];
                    let op_idx = job_next_op_idx[job];
                    let op_times = &challenge.product_processing_times[product][op_idx];
                    let proc_time = op_times[&machine];
    
                    let start_time = time.max(machine_available_time[machine]);
                    let end_time = start_time + proc_time;
    
                    job_schedule[job].push((machine, start_time));
                    job_next_op_idx[job] += 1;
                    job_ready_time[job] = end_time;
                    machine_available_time[machine] = end_time;
                    job_remaining_work[job] -= product_work_times[product][op_idx];
                    if job_remaining_work[job] < 0.0 {
                        job_remaining_work[job] = 0.0;
                    }
    
                    remaining_ops -= 1;
                    scheduled_any = true;
                }
            }
    
            if remaining_ops == 0 {
                break;
            }
    
            // Compute next event time (either machine becoming available or job becoming ready)
            let mut next_time: Option<u32> = None;
            for &t in machine_available_time.iter() {
                if t > time {
                    next_time = Some(next_time.map_or(t, |best| best.min(t)));
                }
            }
            for job in 0..num_jobs {
                if job_next_op_idx[job] < job_ops_len[job] && job_ready_time[job] > time {
                    let t = job_ready_time[job];
                    next_time = Some(next_time.map_or(t, |best| best.min(t)));
                }
            }
    
            // Advance time to next event
            time = next_time.ok_or_else(|| {
                if scheduled_any {
                    anyhow!("No next event time found while operations remain unscheduled")
                } else {
                    anyhow!("No schedulable operations remain; dispatching rules stalled")
                }
            })?;
        }
    
        let makespan = job_ready_time.iter().copied().max().unwrap_or(0);
        Ok(ScheduleResult {
            job_schedule,
            makespan,
        })
    }
    
    
    /// Build per-machine operation sequences from a schedule.
    /// Each machine's sequence is sorted by the operation start times from the given schedule.
    fn build_machine_sequences(
        challenge: &Challenge,
        job_schedule: &Vec<Vec<(usize, u32)>>,
    ) -> Vec<Vec<(usize, usize)>> {
        let mut buckets: Vec<Vec<(u32, usize, usize)>> = vec![Vec::new(); challenge.num_machines];
        for (job, ops) in job_schedule.iter().enumerate() {
            for (op_idx, &(m, start)) in ops.iter().enumerate() {
                buckets[m].push((start, job, op_idx));
            }
        }
        let mut seqs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); challenge.num_machines];
        for m in 0..challenge.num_machines {
            buckets[m].sort_unstable_by_key(|&(start, _, _)| start);
            seqs[m] = buckets[m]
                .iter()
                .map(|&(_, j, i)| (j, i))
                .collect::<Vec<_>>();
        }
        seqs
    }
    
    /// Decode a feasible schedule from fixed per-machine operation sequences.
    /// The decoder respects:
    /// - operation precedence within each job (only schedules job's next operation),
    /// - machine sequences (only schedules the head of each machine queue),
    /// - machine eligibility (via processing time lookup).
    fn decode_from_sequences(
        challenge: &Challenge,
        job_products: &[usize],
        sequences: &Vec<Vec<(usize, usize)>>,
    ) -> Result<ScheduleResult> {
        let num_jobs = challenge.num_jobs;
        let num_machines = challenge.num_machines;
        let mut job_ops_len = vec![0usize; num_jobs];
        for j in 0..num_jobs {
            let p = job_products[j];
            job_ops_len[j] = challenge.product_processing_times[p].len();
        }
    
        // Sanity: total operations in sequences should match sum of job ops
        let total_from_seqs: usize = sequences.iter().map(|s| s.len()).sum();
        let total_ops: usize = job_ops_len.iter().sum();
        if total_from_seqs != total_ops {
            return Err(anyhow!(
                "Sequence size {} != total ops {}",
                total_from_seqs,
                total_ops
            ));
        }
    
        let mut job_schedule = job_ops_len
            .iter()
            .map(|&ops_len| Vec::with_capacity(ops_len))
            .collect::<Vec<_>>();
        let mut job_next_op_idx = vec![0usize; num_jobs];
        let mut job_ready_time = vec![0u32; num_jobs];
        let mut machine_available_time = vec![0u32; num_machines];
        let mut head_idx = vec![0usize; num_machines];
        let mut time = 0u32;
        let mut remaining_ops = total_ops;
    
        while remaining_ops > 0 {
            let mut scheduled_any = false;
    
            // Try to schedule any machine whose head op is ready at current time
            for m in 0..num_machines {
                if head_idx[m] >= sequences[m].len() {
                    continue;
                }
                if machine_available_time[m] > time {
                    continue;
                }
                let (job, op_idx) = sequences[m][head_idx[m]];
                if op_idx != job_next_op_idx[job] || job_ready_time[job] > time {
                    continue;
                }
                let product = job_products[job];
                let op_times = &challenge.product_processing_times[product][op_idx];
                let proc_time = match op_times.get(&m) {
                    Some(&v) => v,
                    None => return Err(anyhow!("Ineligible machine {} for op {} of job {}", m, op_idx, job)),
                };
    
                let start = time.max(job_ready_time[job]).max(machine_available_time[m]);
                let end = start + proc_time;
    
                job_schedule[job].push((m, start));
                job_next_op_idx[job] += 1;
                job_ready_time[job] = end;
                machine_available_time[m] = end;
                head_idx[m] += 1;
                remaining_ops -= 1;
                scheduled_any = true;
            }
    
            if remaining_ops == 0 {
                break;
            }
            if scheduled_any {
                // Try scheduling more at the same time instant
                continue;
            }
    
            // Advance to the next event: earliest time when a machine and its head job are both ready
            let mut next_time = u32::MAX;
            for m in 0..num_machines {
                if head_idx[m] >= sequences[m].len() {
                    continue;
                }
                let (job, _op_idx) = sequences[m][head_idx[m]];
                let t = machine_available_time[m].max(job_ready_time[job]);
                if t < next_time {
                    next_time = t;
                }
            }
            if next_time == u32::MAX {
                return Err(anyhow!("Decoder stalled: no next event found"));
            }
            time = next_time;
        }
    
        let makespan = job_ready_time.iter().copied().max().unwrap_or(0);
        Ok(ScheduleResult { job_schedule, makespan })
    }
    
    /// Compute per-machine completion times for a schedule.
    fn machine_completion_times(
        challenge: &Challenge,
        job_products: &[usize],
        job_schedule: &Vec<Vec<(usize, u32)>>,
    ) -> Vec<u32> {
        let mut ends = vec![0u32; challenge.num_machines];
        for (job, ops) in job_schedule.iter().enumerate() {
            let product = job_products[job];
            for (op_idx, &(m, start)) in ops.iter().enumerate() {
                let pt = challenge.product_processing_times[product][op_idx][&m];
                let end = start + pt;
                if end > ends[m] {
                    ends[m] = end;
                }
            }
        }
        ends
    }
    
    /// Identify the bottleneck (machine, index in its sequence, (job,op_idx)) from a schedule.
    fn bottleneck_from_schedule(
        challenge: &Challenge,
        job_products: &[usize],
        job_schedule: &Vec<Vec<(usize, u32)>>,
        sequences: &Vec<Vec<(usize, usize)>>,
    ) -> (usize, usize, (usize, usize)) {
        // Compute end times per (job, op) for quick lookup
        let mut op_end: Vec<Vec<u32>> = job_schedule
            .iter()
            .enumerate()
            .map(|(j, ops)| {
                let p = job_products[j];
                ops.iter()
                    .enumerate()
                    .map(|(i, &(m, start))| start + challenge.product_processing_times[p][i][&m])
                    .collect::<Vec<_>>()
            })
            .collect();
        // Find max end over all machines and positions
        let mut best_m = 0usize;
        let mut best_pos = 0usize;
        let mut best_end = 0u32;
        for m in 0..challenge.num_machines {
            for (pos, &(j, i)) in sequences[m].iter().enumerate() {
                let end = op_end[j][i];
                if end >= best_end {
                    best_end = end;
                    best_m = m;
                    best_pos = pos;
                }
            }
        }
        let (j, i) = sequences[best_m][best_pos];
        (best_m, best_pos, (j, i))
    }
    
    /// Simple local search on machine sequences:
    /// - Start from current schedule -> machine sequences
    /// - Iteratively target the bottleneck machine
    /// - Try (a) adjacent swap toward earlier position, (b) reassign to an alternate eligible machine (append)
    /// - Accept-improving moves only; stop after patience rounds without improvement or when iterations exhausted
    fn local_search<F>(
        challenge: &Challenge,
        job_products: &[usize],
        current: &ScheduleResult,
        max_iters: usize,
        patience: usize,
        rng: &mut SmallRng,
        save_best: &F,
    ) -> Result<ScheduleResult>
    where
        F: Fn(&ScheduleResult) -> Result<()>,
    {
        let mut best = ScheduleResult {
            job_schedule: current.job_schedule.clone(),
            makespan: current.makespan,
        };
        let mut seqs = build_machine_sequences(challenge, &best.job_schedule);
        let mut no_improve = 0usize;
    
        for _ in 0..max_iters {
            let (bm, bpos, (bj, bi)) =
                bottleneck_from_schedule(challenge, job_products, &best.job_schedule, &seqs);
    
            // Neighborhood 1: swap with previous where possible
            let mut improved = false;
            if bpos > 0 {
                let mut neighbor = seqs.clone();
                neighbor[bm].swap(bpos, bpos - 1);
                let cand = decode_from_sequences(challenge, job_products, &neighbor)?;
                if cand.makespan < best.makespan {
                    best = cand;
                    seqs = build_machine_sequences(challenge, &best.job_schedule);
                    save_best(&best)?;
                    improved = true;
                }
            }
            if improved {
                no_improve = 0;
                continue;
            }
    
            // Neighborhood 2: swap within last few ops near the tail on bottleneck machine
            let len = seqs[bm].len();
            if len >= 3 {
                let start_i = len.saturating_sub(3);
                let mut tried: Vec<usize> = (start_i..(len - 1)).collect();
                tried.shuffle(rng);
                for i in tried {
                    if i == bpos {
                        continue;
                    }
                    let mut neighbor = seqs.clone();
                    neighbor[bm].swap(i, i + 1);
                    let cand = decode_from_sequences(challenge, job_products, &neighbor)?;
                    if cand.makespan < best.makespan {
                        best = cand;
                        seqs = build_machine_sequences(challenge, &best.job_schedule);
                        save_best(&best)?;
                        improved = true;
                        break;
                    }
                }
            }
            if improved {
                no_improve = 0;
                continue;
            }
    
            // Neighborhood 3: move bottleneck op to an alternate eligible machine (append)
            let product = job_products[bj];
            let op_times = &challenge.product_processing_times[product][bi];
            let mut machines: Vec<usize> = op_times.keys().copied().collect();
            machines.shuffle(rng);
            for m2 in machines {
                if m2 == bm {
                    continue;
                }
                let mut neighbor = seqs.clone();
                neighbor[bm].remove(bpos);
                neighbor[m2].push((bj, bi));
                let cand = decode_from_sequences(challenge, job_products, &neighbor)?;
                if cand.makespan < best.makespan {
                    best = cand;
                    seqs = build_machine_sequences(challenge, &best.job_schedule);
                    save_best(&best)?;
                    improved = true;
                    break;
                }
            }
    
            if improved {
                no_improve = 0;
            } else {
                no_improve += 1;
                if no_improve >= patience {
                    break;
                }
            }
        }
        Ok(best)
    }
    
    /// Driver that maps an "effort" knob to search parameters (restarts, randomness, local attempts).
    pub fn solve_challenge_with_effort(
        challenge: &Challenge,
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        effort: usize,
    ) -> Result<()> {
        let (random_restarts, top_k) = if effort == 0 {
            (10usize, 0usize)
        } else if effort == 1 {
            (160usize, 2usize)
        } else {
            // Balance restarts vs. local search time
            let random_restarts = 160usize.saturating_add(20usize.saturating_mul(effort));
            let top_k = 2usize.saturating_mul(effort).max(2);
            (random_restarts, top_k)
        };
        let local_search_tries = 1usize.saturating_add(2usize.saturating_mul(effort));
        solve_challenge_with_params(
            challenge,
            save_solution,
            random_restarts,
            top_k,
            local_search_tries,
        )
    }
    
    fn solve_challenge_with_params(
        challenge: &Challenge,
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        random_restarts: usize,
        top_k: usize,
        local_search_tries: usize,
    ) -> Result<()> {
        let save_best = |best: &ScheduleResult| -> Result<()> {
            save_solution(&Solution {
                job_schedule: best.job_schedule.clone(),
            })
        };
        let num_jobs = challenge.num_jobs;
    
        let mut job_products = Vec::with_capacity(num_jobs);
        for (product, count) in challenge.jobs_per_product.iter().enumerate() {
            for _ in 0..*count {
                job_products.push(product);
            }
        }
        if job_products.len() != num_jobs {
            return Err(anyhow!(
                "Job count mismatch. Expected {}, got {}",
                num_jobs,
                job_products.len()
            ));
        }
    
        let mut product_work_times = Vec::with_capacity(challenge.product_processing_times.len());
        for product_ops in challenge.product_processing_times.iter() {
            let mut work_ops = Vec::with_capacity(product_ops.len());
            for op in product_ops.iter() {
                let avg = average_processing_time(op);
                let min = min_processing_time(op);
                let work = avg * (1.0 - WORK_MIN_WEIGHT) + min * WORK_MIN_WEIGHT;
                work_ops.push(work);
            }
            product_work_times.push(work_ops);
        }
    
        let mut job_ops_len = Vec::with_capacity(num_jobs);
        let mut job_total_work: Vec<f64> = Vec::with_capacity(num_jobs);
        for &product in job_products.iter() {
            let work_ops = &product_work_times[product];
            job_ops_len.push(work_ops.len());
            job_total_work.push(work_ops.iter().sum());
        }
    
        let rules = [
            DispatchRule::MostWorkRemaining,
            DispatchRule::MostOpsRemaining,
            DispatchRule::LeastFlexibility,
            DispatchRule::ShortestProcTime,
            DispatchRule::LongestProcTime,
        ];
    
        let mut best_result: Option<ScheduleResult> = None;
        for rule in rules.iter().copied() {
            let result = run_dispatch_rule(
                challenge,
                &job_products,
                &product_work_times,
                &job_ops_len,
                &job_total_work,
                rule,
                None,
                None,
            )?;
            let is_better = best_result
                .as_ref()
                .map_or(true, |best| result.makespan < best.makespan);
            if is_better {
                best_result = Some(result);
            }
        }
    
        let mut best_result = best_result.ok_or_else(|| anyhow!("No valid schedule produced"))?;
        save_best(&best_result)?;
    
        let mut top_restarts: Vec<RestartResult> = Vec::new();
    
        if random_restarts > 0 {
            let mut rng = SmallRng::from_seed(challenge.seed);
            for _ in 1..=random_restarts {
                let seed = rng.r#gen::<u64>();
                let rule = rules[rng.gen_range(0..rules.len())];
                let random_top_k = rng.gen_range(2..=5);
                let mut local_rng = SmallRng::seed_from_u64(seed);
                let result = run_dispatch_rule(
                    challenge,
                    &job_products,
                    &product_work_times,
                    &job_ops_len,
                    &job_total_work,
                    rule,
                    Some(random_top_k),
                    Some(&mut local_rng),
                )?;
                let makespan = result.makespan;
                let is_better = makespan < best_result.makespan;
                if is_better {
                    best_result = result;
                    save_best(&best_result)?;
                }
    
                if top_k > 0 {
                    top_restarts.push(RestartResult {
                        makespan,
                        rule,
                        random_top_k,
                        seed,
                    });
                    top_restarts.sort_by(|a, b| a.makespan.cmp(&b.makespan));
                    if top_restarts.len() > top_k {
                        top_restarts.pop();
                    }
                }
            }
        }
    
        // Focused local improvement on the best found schedule
        {
            let mut rng = SmallRng::from_seed(challenge.seed ^ 0x9E37_79B9_u64);
            let total_ops: usize = job_ops_len.iter().sum();
            let max_iters = (total_ops / 2).max(50).min(600);
            let patience = 25usize.min(max_iters / 2);
            let improved = local_search(
                challenge,
                &job_products,
                &best_result,
                max_iters,
                patience,
                &mut rng,
                &save_best,
            )?;
            if improved.makespan < best_result.makespan {
                best_result = improved;
                save_best(&best_result)?;
            }
        }
    
        // Optional additional local attempts around best restart seeds
        if !top_restarts.is_empty() && local_search_tries > 0 {
            for (idx, restart) in top_restarts.iter().enumerate() {
                if idx >= 2 {
                    break; // limit extra LS attempts
                }
                let mut rng = SmallRng::seed_from_u64(restart.seed ^ 0x85EB_CA6B_u64);
                let total_ops: usize = job_ops_len.iter().sum();
                let max_iters = (total_ops / 3).max(30).min(400);
                let patience = 15usize.min(max_iters / 2);
                let improved = local_search(
                    challenge,
                    &job_products,
                    &best_result,
                    max_iters,
                    patience,
                    &mut rng,
                    &save_best,
                )?;
                if improved.makespan < best_result.makespan {
                    best_result = improved;
                    save_best(&best_result)?;
                }
            }
        }
    
        save_solution(&Solution {
            job_schedule: best_result.job_schedule,
        })?;
        Ok(())
    }
    let _ = solve_challenge_with_effort(challenge, save_solution, DEFAULT_EFFORT);
    Ok(())
    // EVOLVE-BLOCK-END
}
    