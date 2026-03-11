// DO NOT CHANGE THESE IMPORTS
use crate::challenge::{Challenge, Solution};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use rand::prelude::{SliceRandom, IteratorRandom};

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    // EVOLVE-BLOCK-START

    use std::time::{Duration, Instant};

    #[derive(Serialize, Deserialize, Clone, Debug)]
    struct Hyperparameters {
        // Number of construction restarts (upper bound; time limit may cut earlier)
        restarts: usize,
        // Max iterations of local search per restart
        ls_iterations: usize,
        // Number of selected items considered as removal candidates (lowest contribution)
        ls_selected_consider: usize,
        // Sample size of unselected items per swap evaluation
        ls_unselected_sample: usize,
        // LNS: maximum number of worst items to drop (adaptive 3..=lns_drop_k)
        lns_drop_k: usize,
        // GRASP: top-k randomized choice during greedy addition
        grasp_top_k: usize,
        // Sampled 1-2 swap: number of candidate pairs to test per considered removed item
        two_add_pair_samples: usize,
    }

    impl Default for Hyperparameters {
        fn default() -> Self {
            Hyperparameters {
                restarts: 10_000,
                ls_iterations: 1_000_000,
                ls_selected_consider: 60,
                ls_unselected_sample: 400,
                lns_drop_k: 15,
                grasp_top_k: 6,
                two_add_pair_samples: 150,
            }
        }
    }

    /// Parse hyperparameters from serde_json::Map; falls back to defaults if missing.
    fn parse_hyperparameters(map: &Option<Map<String, Value>>) -> Hyperparameters {
        let mut hp = Hyperparameters::default();
        if let Some(m) = map {
            if let Some(v) = m.get("restarts").and_then(|v| v.as_u64()) {
                hp.restarts = v as usize;
            }
            if let Some(v) = m.get("ls_iterations").and_then(|v| v.as_u64()) {
                hp.ls_iterations = v as usize;
            }
            if let Some(v) = m.get("ls_selected_consider").and_then(|v| v.as_u64()) {
                hp.ls_selected_consider = v as usize;
            }
            if let Some(v) = m.get("ls_unselected_sample").and_then(|v| v.as_u64()) {
                hp.ls_unselected_sample = v as usize;
            }
            if let Some(v) = m.get("lns_drop_k").and_then(|v| v.as_u64()) {
                hp.lns_drop_k = v as usize;
            }
            if let Some(v) = m.get("grasp_top_k").and_then(|v| v.as_u64()) {
                hp.grasp_top_k = v as usize;
            }
            if let Some(v) = m.get("two_add_pair_samples").and_then(|v| v.as_u64()) {
                hp.two_add_pair_samples = v as usize;
            }
        }
        hp
    }

    /// Build sparse adjacency list of positive interactions for quick marginal gain updates.
    fn build_adjacency(interactions: &Vec<Vec<i32>>) -> Vec<Vec<(usize, i32)>> {
        let n = interactions.len();
        let mut adj: Vec<Vec<(usize, i32)>> = vec![Vec::new(); n];
        for i in 0..n {
            let row = &interactions[i];
            for j in 0..n {
                let v = row[j];
                if i != j && v > 0 {
                    adj[i].push((j, v));
                }
            }
        }
        adj
    }

    /// Precompute item "potentials" = sum of all its positive interactions; used for seeding.
    fn compute_potentials(adj: &Vec<Vec<(usize, i32)>>) -> Vec<i64> {
        let n = adj.len();
        let mut pot = vec![0i64; n];
        for i in 0..n {
            let mut s: i64 = 0;
            for &(_, v) in &adj[i] {
                s += v as i64;
            }
            pot[i] = s;
        }
        pot
    }

    /// Incremental state for selection with fast marginal gain maintenance.
    struct State<'a> {
        n: usize,
        selected: Vec<bool>,
        pos: Vec<usize>, // index in items or usize::MAX if not selected
        items: Vec<usize>,
        weight: u32,
        value: i64,
        gains: Vec<i64>,
        weights: &'a [u32],
        adj: &'a Vec<Vec<(usize, i32)>>,
        capacity: u32,
    }

    impl<'a> State<'a> {
        /// Create an empty feasible state with no items selected.
        fn new(weights: &'a [u32], adj: &'a Vec<Vec<(usize, i32)>>, capacity: u32) -> Self {
            let n = weights.len();
            State {
                n,
                selected: vec![false; n],
                pos: vec![usize::MAX; n],
                items: Vec::with_capacity(n.min(1024)),
                weight: 0,
                value: 0,
                gains: vec![0i64; n],
                weights,
                adj,
                capacity,
            }
        }

        /// Reset to empty selection and clear all counters.
        fn clear(&mut self) {
            self.selected.fill(false);
            self.pos.fill(usize::MAX);
            self.items.clear();
            self.weight = 0;
            self.value = 0;
            self.gains.fill(0);
        }

        /// Add an item; increases total value by its current marginal gain and updates neighbor gains.
        fn add_item(&mut self, i: usize) {
            debug_assert!(!self.selected[i], "add_item: item already selected");
            debug_assert!(self.weight + self.weights[i] <= self.capacity, "add_item: capacity exceeded");
            let delta = self.gains[i];
            self.value += delta;
            self.weight += self.weights[i];
            for &(j, v) in &self.adj[i] {
                self.gains[j] += v as i64;
            }
            self.selected[i] = true;
            self.pos[i] = self.items.len();
            self.items.push(i);
        }

        /// Remove an item; decreases total value by its current contribution and updates neighbor gains.
        fn remove_item(&mut self, i: usize) {
            debug_assert!(self.selected[i], "remove_item: item not selected");
            let delta = self.gains[i];
            self.value -= delta;
            self.weight -= self.weights[i];
            for &(j, v) in &self.adj[i] {
                self.gains[j] -= v as i64;
            }
            self.selected[i] = false;
            let idx = self.pos[i];
            debug_assert!(idx != usize::MAX);
            let last = self.items.pop().unwrap();
            if idx < self.items.len() {
                self.items[idx] = last;
                self.pos[last] = idx;
            }
            self.pos[i] = usize::MAX;
        }

        /// Return an RCL (restricted candidate list) of up to top_k add candidates scored by blended (gain,potential)/weight.
        fn top_add_candidates(&self, pot: &Vec<i64>, top_k: usize, beta: f64) -> Vec<usize> {
            let cap_left = self.capacity - self.weight;
            if cap_left == 0 || top_k == 0 {
                return Vec::new();
            }
            let mut best: Vec<(usize, f64)> = Vec::with_capacity(top_k);
            for i in 0..self.n {
                if self.selected[i] {
                    continue;
                }
                let w = self.weights[i];
                if w > cap_left {
                    continue;
                }
                let gain = self.gains[i] as f64;
                let score = (beta * gain + (1.0 - beta) * (pot[i] as f64)) / (w as f64);
                if score <= 0.0 {
                    continue;
                }
                if best.len() < top_k {
                    best.push((i, score));
                    // insertion sort for small k
                    let mut j = best.len();
                    while j > 1 && best[j - 1].1 > best[j - 2].1 {
                        best.swap(j - 1, j - 2);
                        j -= 1;
                    }
                } else if score > best.last().unwrap().1 {
                    best.pop();
                    best.push((i, score));
                    let mut j = best.len();
                    while j > 1 && best[j - 1].1 > best[j - 2].1 {
                        best.swap(j - 1, j - 2);
                        j -= 1;
                    }
                }
            }
            best.into_iter().map(|(i, _)| i).collect()
        }

        /// GRASP-style randomized construction seeded by potential density; then expand by RCL additions.
        fn construct_grasp<R: Rng>(&mut self, pot: &Vec<i64>, rng: &mut R, grasp_top_k: usize) {
            self.clear();

            // Choose a seed among top K by potential density
            let k = (self.n / 10).max(20);
            let mut order: Vec<usize> = (0..self.n).collect();
            order.sort_by(|&a, &b| {
                let da = (pot[a] as f64) / (self.weights[a] as f64);
                let db = (pot[b] as f64) / (self.weights[b] as f64);
                db.partial_cmp(&da).unwrap()
            });
            let top = &order[..k.min(order.len())];
            let seed = if !top.is_empty() {
                top[rng.gen_range(0..top.len())]
            } else {
                rng.gen_range(0..self.n)
            };

            if self.weights[seed] <= self.capacity {
                self.add_item(seed);
            } else {
                return;
            }

            // Iteratively add using RCL
            loop {
                let l = self.items.len();
                let beta = if l < 3 { 0.1 } else if l < 8 { 0.6 } else { 0.92 };
                let candidates = self.top_add_candidates(pot, grasp_top_k.max(1), beta);
                if candidates.is_empty() {
                    break;
                }
                let pick = if candidates.len() == 1 {
                    candidates[0]
                } else {
                    candidates[rng.gen_range(0..candidates.len())]
                };
                let gain = self.gains[pick];
                if gain > 0 || l < 4 {
                    self.add_item(pick);
                } else {
                    break;
                }
            }
        }

        /// Greedy improvement: keep adding any positive marginal gain item by best density until capacity or no improvement.
        fn greedy_improve_by_add(&mut self) -> bool {
            let mut improved = false;
            loop {
                let cap_left = self.capacity - self.weight;
                if cap_left == 0 {
                    break;
                }
                let mut best_i = None;
                let mut best_gain_per_w = 0.0f64;
                let mut best_gain = 0i64;
                for i in 0..self.n {
                    if self.selected[i] {
                        continue;
                    }
                    let w = self.weights[i];
                    if w > cap_left {
                        continue;
                    }
                    let gain = self.gains[i];
                    if gain <= 0 {
                        continue;
                    }
                    let dens = (gain as f64) / (w as f64);
                    if dens > best_gain_per_w {
                        best_gain_per_w = dens;
                        best_gain = gain;
                        best_i = Some(i);
                    }
                }
                if let Some(i) = best_i {
                    if best_gain > 0 {
                        self.add_item(i);
                        improved = true;
                        continue;
                    }
                }
                break;
            }
            improved
        }

        /// Sampled 1-1 swap: try replacing low-contribution selected items with better unselected items.
        fn one_one_swap_improve<R: Rng>(
            &mut self,
            interactions: &Vec<Vec<i32>>,
            rng: &mut R,
            ls_selected_consider: usize,
            ls_unselected_sample: usize,
        ) -> bool {
            if self.items.is_empty() {
                return false;
            }
            // Prepare selected contributions
            let mut selected_with_contr: Vec<(usize, i64, u32)> = self
                .items
                .iter()
                .map(|&a| (a, self.gains[a], self.weights[a]))
                .collect();

            selected_with_contr.sort_by(|&(_, ca, wa), &(_, cb, wb)| {
                let da = (ca as f64) / (wa as f64);
                let db = (cb as f64) / (wb as f64);
                da.partial_cmp(&db).unwrap()
            });

            let consider_k = ls_selected_consider.min(selected_with_contr.len());
            let mut best_delta = 0i64;
            let mut best_pair: Option<(usize, usize)> = None;

            for &(a, contr_a, wa) in selected_with_contr.iter().take(consider_k) {
                let cap_after_remove = self.capacity - (self.weight - wa);
                if cap_after_remove == 0 {
                    continue;
                }
                // Feasible unselected items after removing a
                let mut feasibles: Vec<usize> = Vec::new();
                feasibles.reserve(self.n);
                for i in 0..self.n {
                    if self.selected[i] {
                        continue;
                    }
                    if self.weights[i] <= cap_after_remove {
                        feasibles.push(i);
                    }
                }
                if feasibles.is_empty() {
                    continue;
                }
                if feasibles.len() > ls_unselected_sample {
                    feasibles.shuffle(rng);
                    feasibles.truncate(ls_unselected_sample);
                }

                for &b in &feasibles {
                    let inter_ab = interactions[a][b] as i64;
                    let delta = -contr_a + (self.gains[b] - inter_ab);
                    if delta > best_delta {
                        best_delta = delta;
                        best_pair = Some((a, b));
                    }
                }
            }

            if let Some((a, b)) = best_pair {
                if best_delta > 0 {
                    self.remove_item(a);
                    self.add_item(b);
                    return true;
                }
            }
            false
        }

        /// Sampled 1-2 swap: remove one weak item and try adding two items that collectively fit and improve value.
        fn one_two_swap_improve<R: Rng>(
            &mut self,
            interactions: &Vec<Vec<i32>>,
            rng: &mut R,
            ls_selected_consider: usize,
            pair_samples: usize,
        ) -> bool {
            if self.items.len() < 1 {
                return false;
            }
            // Prepare worst contributors
            let mut selected_with_contr: Vec<(usize, i64, u32)> = self
                .items
                .iter()
                .map(|&a| (a, self.gains[a], self.weights[a]))
                .collect();
            selected_with_contr.sort_by(|&(_, ca, wa), &(_, cb, wb)| {
                let da = (ca as f64) / (wa as f64);
                let db = (cb as f64) / (wb as f64);
                da.partial_cmp(&db).unwrap()
            });
            let consider_k = ls_selected_consider.min(selected_with_contr.len());

            for &(a, contr_a, wa) in selected_with_contr.iter().take(consider_k) {
                let cap_after_remove = self.capacity - (self.weight - wa);
                if cap_after_remove < 2 {
                    continue;
                }
                // Build a pool biased by gain density
                let mut pool: Vec<usize> = Vec::new();
                for i in 0..self.n {
                    if self.selected[i] {
                        continue;
                    }
                    if self.weights[i] < cap_after_remove {
                        pool.push(i);
                    }
                }
                if pool.len() < 2 {
                    continue;
                }
                pool.sort_by(|&x, &y| {
                    let dx = (self.gains[x] as f64) / (self.weights[x] as f64);
                    let dy = (self.gains[y] as f64) / (self.weights[y] as f64);
                    dy.partial_cmp(&dx).unwrap()
                });
                let keep = pool.len().min(250);
                pool.truncate(keep);

                let mut samples = 0usize;
                while samples < pair_samples {
                    if pool.len() < 2 {
                        break;
                    }
                    let b_idx = rng.gen_range(0..pool.len());
                    let mut c_idx = rng.gen_range(0..pool.len());
                    if c_idx == b_idx {
                        c_idx = (c_idx + 1) % pool.len();
                    }
                    let b = pool[b_idx];
                    let c = pool[c_idx];
                    let wsum = self.weights[b] + self.weights[c];
                    if wsum > cap_after_remove {
                        samples += 1;
                        continue;
                    }

                    let inter_ab = interactions[a][b] as i64;
                    let inter_ac = interactions[a][c] as i64;
                    let inter_bc = interactions[b][c] as i64;

                    // Removing a: -contr_a
                    // Adding b: gains[b] - inter_ab (since a removed)
                    // Adding c: gains[c] - inter_ac + inter_bc (gain between b and c counted once)
                    let delta = -contr_a + (self.gains[b] - inter_ab) + (self.gains[c] - inter_ac + inter_bc);
                    if delta > 0 {
                        self.remove_item(a);
                        self.add_item(b);
                        self.add_item(c);
                        return true;
                    }

                    samples += 1;
                }
            }
            false
        }
    }

    /// If state's value is best so far, save solution and update trackers.
    fn maybe_save(
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        state: &State<'_>,
        best_value: &mut i64,
        best_items: &mut Vec<usize>,
    ) -> Result<()> {
        if state.value > *best_value {
            *best_value = state.value;
            *best_items = state.items.clone();
            save_solution(&Solution {
                items: best_items.clone(),
            })?;
        }
        Ok(())
    }

    let hp = parse_hyperparameters(&_hyperparameters);

    let n = challenge.num_items;
    let weights = &challenge.weights;
    let capacity = challenge.max_weight;
    let interactions = &challenge.interaction_values;

    // Precompute sparse adjacency and potentials
    let adj = build_adjacency(interactions);
    let pot = compute_potentials(&adj);

    // RNG seeded by challenge
    let mut rng = SmallRng::from_seed(challenge.seed);

    // Time management
    let start_time = Instant::now();
    let time_limit = Duration::from_millis(29_500);

    // Global best trackers
    let mut best_items: Vec<usize> = Vec::new();
    let mut best_value: i64 = -1;

    // Multi-start construction + local search
    let max_restarts = hp.restarts.max(1);
    let mut state = State::new(weights, &adj, capacity);

    let mut rest = 0usize;
    while rest < max_restarts {
        if start_time.elapsed() >= time_limit {
            break;
        }

        // GRASP construct with a randomized seed and RCL additions
        state.construct_grasp(&pot, &mut rng, hp.grasp_top_k);

        // Greedy add improvements
        state.greedy_improve_by_add();
        // Save if best
        maybe_save(save_solution, &state, &mut best_value, &mut best_items)?;

        // Local search: iterative improvement with add, 1-1 swap, 1-2 swap, LNS and shaking
        let mut iter = 0usize;
        let mut no_improve_iters = 0usize;
        while iter < hp.ls_iterations {
            if start_time.elapsed() >= time_limit {
                break;
            }
            let mut improved = false;

            // Cheap adds
            if state.greedy_improve_by_add() {
                improved = true;
                no_improve_iters = 0;
                maybe_save(save_solution, &state, &mut best_value, &mut best_items)?;
                if start_time.elapsed() >= time_limit {
                    break;
                }
            }

            // 1-1 swap
            if state.one_one_swap_improve(interactions, &mut rng, hp.ls_selected_consider, hp.ls_unselected_sample) {
                improved = true;
                no_improve_iters = 0;
                maybe_save(save_solution, &state, &mut best_value, &mut best_items)?;
            }

            // 1-2 swap
            if !improved {
                if state.one_two_swap_improve(interactions, &mut rng, hp.ls_selected_consider, hp.two_add_pair_samples) {
                    improved = true;
                    no_improve_iters = 0;
                    maybe_save(save_solution, &state, &mut best_value, &mut best_items)?;
                }
            }

            // LNS kick if stuck: drop several worst items and refill greedily
            if !improved && state.items.len() > 3 && hp.lns_drop_k > 0 {
                let mut tmp = State::new(weights, &adj, capacity);
                // Clone current state
                tmp.selected.copy_from_slice(&state.selected);
                tmp.pos.copy_from_slice(&state.pos);
                tmp.items = state.items.clone();
                tmp.weight = state.weight;
                tmp.value = state.value;
                tmp.gains.copy_from_slice(&state.gains);

                // Identify worst contributors by contribution density
                let mut contrs: Vec<(usize, f64)> = tmp
                    .items
                    .iter()
                    .map(|&a| {
                        let c = tmp.gains[a] as f64 / (tmp.weights[a] as f64);
                        (a, c)
                    })
                    .collect();
                contrs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                let drop_max = hp.lns_drop_k.min(contrs.len()).max(1);
                let k = if drop_max >= 3 { rng.gen_range(3..=drop_max) } else { drop_max };
                for i in 0..k {
                    let a = contrs[i].0;
                    if tmp.selected[a] {
                        tmp.remove_item(a);
                    }
                }
                // Refill greedily
                tmp.greedy_improve_by_add();

                if tmp.value > state.value {
                    state = tmp;
                    improved = true;
                    no_improve_iters = 0;
                    maybe_save(save_solution, &state, &mut best_value, &mut best_items)?;
                }
            }

            // Small random shake if still stuck
            if !improved {
                no_improve_iters += 1;
                if no_improve_iters >= 10 && state.items.len() > 5 {
                    let shake_k = 2usize.min(state.items.len() - 1);
                    for _ in 0..shake_k {
                        let idx = rng.gen_range(0..state.items.len());
                        let a = state.items[idx];
                        state.remove_item(a);
                    }
                    state.greedy_improve_by_add();
                    maybe_save(save_solution, &state, &mut best_value, &mut best_items)?;
                    no_improve_iters = 0;
                } else {
                    // allow some stagnation iterations; if no improvement quickly, break
                    if no_improve_iters >= 3 {
                        break;
                    }
                }
            } else {
                no_improve_iters = 0;
            }
            iter += 1;
        }

        maybe_save(save_solution, &state, &mut best_value, &mut best_items)?;
        rest += 1;
    }

    // Fallback: ensure at least some feasible solution is saved
    let selected: Vec<usize> = if best_items.is_empty() {
        // Light greedy by potential density for fallback
        let mut order: Vec<usize> = (0..n).collect();
        let pot_dense = compute_potentials(&adj);
        order.sort_by(|&a, &b| {
            let da = (pot_dense[a] as f64) / (weights[a] as f64);
            let db = (pot_dense[b] as f64) / (weights[b] as f64);
            db.partial_cmp(&da).unwrap()
        });
        let mut total_weight: u32 = 0;
        let mut fallback: Vec<usize> = Vec::new();
        for i in order {
            if total_weight + weights[i] <= capacity {
                fallback.push(i);
                total_weight += weights[i];
            }
        }
        // Save fallback immediately
        save_solution(&Solution { items: fallback.clone() })?;
        fallback
    } else {
        best_items.clone()
    };
    // EVOLVE-BLOCK-END

    save_solution(&Solution { items: selected })?;
    Ok(())
}