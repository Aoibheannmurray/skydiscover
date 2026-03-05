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
    
    fn average_processing_time(operation: &HashMap<usize, u32>) -> f64 {
        if operation.is_empty() {
            return 0.0;
        }
        let sum: u32 = operation.values().sum();
        sum as f64 / operation.len() as f64
    }
    
    fn min_processing_time(operation: &HashMap<usize, u32>) -> f64 {
        operation.values().copied().min().unwrap_or(0) as f64
    }
    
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
    }
    
    struct ScheduleResult {
        job_schedule: Vec<Vec<(usize, u32)>>,
        makespan: u32,
    }
    
    fn better_candidate(candidate: &Candidate, best: &Candidate, eps: f64) -> bool {
        if candidate.priority > best.priority + eps {
            return true;
        }
        if (candidate.priority - best.priority).abs() <= eps {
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
        false
    }
    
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
    
                        let earliest_end = earliest_end_time(time, &machine_available_time, op_times);
                        let machine_end = time.max(machine_available_time[machine]) + proc_time;
                        if machine_end != earliest_end {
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
    
                        let earliest_end = earliest_end_time(time, &machine_available_time, op_times);
                        let machine_end = time.max(machine_available_time[machine]) + proc_time;
                        if machine_end != earliest_end {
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
    
    
    #[derive(Clone)]
    struct Machine {
        intervals: Vec<(u32, u32)>,
    }

    impl Machine {
        fn new() -> Self {
            Self {
                intervals: Vec::with_capacity(32),
            }
        }

        fn insert(&mut self, ready_time: u32, proc_time: u32) -> u32 {
            let mut start_time = ready_time;
            for i in 0..self.intervals.len() {
                let (s, e) = self.intervals[i];
                if start_time + proc_time <= s {
                    self.intervals.insert(i, (start_time, start_time + proc_time));
                    return start_time;
                }
                if start_time < e {
                    start_time = e;
                }
            }
            self.intervals.push((start_time, start_time + proc_time));
            start_time
        }

        fn clear(&mut self) {
            self.intervals.clear();
        }
    }

    fn evaluate(
        os: &[usize],
        ma: &[Vec<usize>],
        challenge: &Challenge,
        job_products: &[usize],
        machines: &mut [Machine],
        job_next_op: &mut [usize],
        job_ready: &mut [u32],
        schedule: &mut [Vec<(usize, u32)>],
    ) -> u32 {
        for m in machines.iter_mut() {
            m.clear();
        }
        job_next_op.fill(0);
        job_ready.fill(0);
        for s in schedule.iter_mut() {
            s.clear();
        }

        let mut makespan = 0;
        for &job in os {
            let op_idx = job_next_op[job];
            let product = job_products[job];
            let machine = ma[job][op_idx];
            let proc_time = challenge.product_processing_times[product][op_idx][&machine];

            let start_time = machines[machine].insert(job_ready[job], proc_time);
            let end_time = start_time + proc_time;

            job_ready[job] = end_time;
            job_next_op[job] += 1;
            schedule[job].push((machine, start_time));

            if end_time > makespan {
                makespan = end_time;
            }
        }
        makespan
    }

    enum Move {
        OsSwap(usize, usize),
        MaChange(usize, usize, usize, usize),
    }

    fn apply_random_move(
        os: &mut [usize],
        ma: &mut [Vec<usize>],
        eligible_machines: &[Vec<Vec<usize>>],
        flexible_ops: &[(usize, usize)],
        rng: &mut SmallRng,
    ) -> Move {
        let mut r = rng.gen_range(0..100);
        if flexible_ops.is_empty() {
            r = rng.gen_range(50..100);
        }

        if r < 50 {
            let &(job, op_idx) = flexible_ops.choose(rng).unwrap();
            let eligible = &eligible_machines[job][op_idx];
            let old_m = ma[job][op_idx];
            let mut new_m = eligible[rng.gen_range(0..eligible.len())];
            while new_m == old_m {
                new_m = eligible[rng.gen_range(0..eligible.len())];
            }
            ma[job][op_idx] = new_m;
            Move::MaChange(job, op_idx, old_m, new_m)
        } else if r < 80 {
            if os.len() > 2 {
                let mut attempts = 0;
                let mut idx = rng.gen_range(0..os.len() - 1);
                while attempts < 10 && os[idx] == os[idx + 1] {
                    idx = rng.gen_range(0..os.len() - 1);
                    attempts += 1;
                }
                os.swap(idx, idx + 1);
                Move::OsSwap(idx, idx + 1)
            } else if os.len() == 2 {
                os.swap(0, 1);
                Move::OsSwap(0, 1)
            } else {
                Move::OsSwap(0, 0)
            }
        } else {
            if os.len() > 1 {
                let mut attempts = 0;
                let mut idx1 = rng.gen_range(0..os.len());
                let mut idx2 = rng.gen_range(0..os.len());
                while attempts < 10 && os[idx1] == os[idx2] {
                    idx1 = rng.gen_range(0..os.len());
                    idx2 = rng.gen_range(0..os.len());
                    attempts += 1;
                }
                os.swap(idx1, idx2);
                Move::OsSwap(idx1, idx2)
            } else {
                Move::OsSwap(0, 0)
            }
        }
    }

    fn undo_move(m: &Move, os: &mut [usize], ma: &mut [Vec<usize>]) {
        match *m {
            Move::OsSwap(i, j) => {
                os.swap(i, j);
            }
            Move::MaChange(job, op_idx, old_m, _) => {
                ma[job][op_idx] = old_m;
            }
        }
    }

    pub fn solve_challenge_with_effort(
        challenge: &Challenge,
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        _effort: usize,
    ) -> Result<()> {
        use std::time::{Instant, Duration};
        let start_time_sa = Instant::now();

        let num_jobs = challenge.num_jobs;
        let mut job_products = Vec::with_capacity(num_jobs);
        for (product, count) in challenge.jobs_per_product.iter().enumerate() {
            for _ in 0..*count {
                job_products.push(product);
            }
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

        let mut rng = SmallRng::seed_from_u64(challenge.seed);
        for _ in 0..30 {
            let rule = rules[rng.gen_range(0..rules.len())];
            let result = run_dispatch_rule(
                challenge,
                &job_products,
                &product_work_times,
                &job_ops_len,
                &job_total_work,
                rule,
                Some(rng.gen_range(2..=4)),
                Some(&mut rng),
            )?;
            if result.makespan < best_result.as_ref().unwrap().makespan {
                best_result = Some(result);
            }
        }

        let best_result = best_result.ok_or_else(|| anyhow!("No valid schedule produced"))?;
        
        save_solution(&Solution {
            job_schedule: best_result.job_schedule.clone(),
        })?;

        let total_ops = job_ops_len.iter().sum::<usize>();
        let mut ops = Vec::with_capacity(total_ops);
        for job in 0..num_jobs {
            for (op_idx, &(machine, start_time)) in best_result.job_schedule[job].iter().enumerate() {
                ops.push((start_time, job, op_idx, machine));
            }
        }
        ops.sort_unstable_by_key(|&(start_time, _, _, _)| start_time);

        let mut os = Vec::with_capacity(total_ops);
        let mut ma = vec![Vec::new(); num_jobs];
        for job in 0..num_jobs {
            ma[job] = vec![0; job_ops_len[job]];
        }

        for &(_, job, op_idx, machine) in &ops {
            os.push(job);
            ma[job][op_idx] = machine;
        }

        let mut eligible_machines = vec![Vec::new(); num_jobs];
        let mut flexible_ops = Vec::new();
        for job in 0..num_jobs {
            let product = job_products[job];
            let ops = &challenge.product_processing_times[product];
            eligible_machines[job] = vec![Vec::new(); ops.len()];
            for (op_idx, op) in ops.iter().enumerate() {
                for &m in op.keys() {
                    eligible_machines[job][op_idx].push(m);
                }
                if eligible_machines[job][op_idx].len() > 1 {
                    flexible_ops.push((job, op_idx));
                }
            }
        }

        let mut machines = vec![Machine::new(); challenge.num_machines];
        let mut job_next_op = vec![0; num_jobs];
        let mut job_ready = vec![0; num_jobs];
        let mut schedule = vec![Vec::new(); num_jobs];

        let mut current_makespan = best_result.makespan;
        let mut best_makespan = current_makespan;
        let mut best_schedule = best_result.job_schedule.clone();

        let time_limit = Duration::from_millis(14000);
        let t_start = (current_makespan as f64) * 0.03;
        let t_end = 0.001;
        
        let mut iter = 0;
        let mut last_save = Instant::now();

        loop {
            iter += 1;
            if iter % 1000 == 0 {
                if start_time_sa.elapsed() > time_limit {
                    break;
                }
            }

            let elapsed = start_time_sa.elapsed().as_secs_f64();
            let duration = time_limit.as_secs_f64();
            let fraction = (elapsed / duration).min(1.0);
            let t = t_start * (t_end / t_start).powf(fraction);

            let m = apply_random_move(&mut os, &mut ma, &eligible_machines, &flexible_ops, &mut rng);

            let new_makespan = evaluate(
                &os,
                &ma,
                challenge,
                &job_products,
                &mut machines,
                &mut job_next_op,
                &mut job_ready,
                &mut schedule,
            );

            let delta = new_makespan as f64 - current_makespan as f64;
            if delta <= 0.0 || rng.gen::<f64>() < (-delta / t).exp() {
                current_makespan = new_makespan;
                if current_makespan < best_makespan {
                    best_makespan = current_makespan;
                    best_schedule = schedule.clone();
                    
                    if last_save.elapsed() > Duration::from_millis(500) {
                        let _ = save_solution(&Solution {
                            job_schedule: best_schedule.clone(),
                        });
                        last_save = Instant::now();
                    }
                }
            } else {
                undo_move(&m, &mut os, &mut ma);
            }
        }

        save_solution(&Solution {
            job_schedule: best_schedule,
        })?;

        Ok(())
    }
    let _ = solve_challenge_with_effort(challenge, save_solution, DEFAULT_EFFORT);
    Ok(())
    // EVOLVE-BLOCK-END
}
    