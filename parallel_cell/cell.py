import numpy as np

class MAVEParallelCellularSim:
    def __init__(self, grid_size=100, num_variants=50, seed=42):
        self.rng = np.random.default_rng(seed)
        self.grid_size = grid_size
        self.num_variants = num_variants
        
        # Assign true functional scores to variants:
        # Variant 0 = Wild-Type (score = 0.0)
        # Others = Deleterious (< 0) or Beneficial/Resistant (> 0)
        self.true_effects = self.rng.normal(loc=-0.15, scale=0.35, size=num_variants)
        self.true_effects[0] = 0.0  # Wild-Type baseline
        
        # Initialize 2D grid with random variant assignments (pooled library)
        self.grid_variants = self.rng.integers(0, num_variants, size=(grid_size, grid_size))
        
        # Initialize cell viability/growth state (1.0 = healthy baseline)
        self.cell_state = np.ones((grid_size, grid_size), dtype=np.float64)
        
        # Record initial baseline counts (Pre-selection sequencing)
        self.initial_counts = self._count_variants()

    def _count_variants(self):
        counts = np.bincount(self.grid_variants.ravel(), minlength=self.num_variants)
        return counts

    def _get_neighborhood_mean(self, matrix):
        """Computes the average state of the 8 Moore neighbors in parallel (toroidal wrap)."""
        neighbors_sum = (
            np.roll(matrix, 1, axis=0) + np.roll(matrix, -1, axis=0) +
            np.roll(matrix, 1, axis=1) + np.roll(matrix, -1, axis=1) +
            np.roll(np.roll(matrix, 1, axis=0), 1, axis=1) +
            np.roll(np.roll(matrix, 1, axis=0), -1, axis=1) +
            np.roll(np.roll(matrix, -1, axis=0), 1, axis=1) +
            np.roll(np.roll(matrix, -1, axis=0), -1, axis=1)
        )
        return neighbors_sum / 8.0

    def step(self, selection_pressure=0.5, competition_weight=0.2):
        """Executes one synchronous parallel update across all cells."""
        # 1. Intrinsic variant fitness effect
        variant_fitness = self.true_effects[self.grid_variants]
        
        # 2. Local neighborhood interaction (spatial competition / crowding)
        local_density = self._get_neighborhood_mean(self.cell_state)
        
        # 3. Parallel state update rule
        delta = (variant_fitness * selection_pressure) - (competition_weight * (local_density - 1.0))
        self.cell_state = np.clip(self.cell_state + delta, 0.0, 2.0)
        
        # 4. Cell death & replacement: dead cells (state <= 0.1) are replaced by fit neighbors
        dead_mask = self.cell_state <= 0.1
        if np.any(dead_mask):
            # Shift grid to simulate division from a neighboring cell
            neighbor_variants = np.roll(self.grid_variants, shift=1, axis=0)
            neighbor_states = np.roll(self.cell_state, shift=1, axis=0)
            
            # Replace dead cells only if the neighbor is viable
            replace_mask = dead_mask & (neighbor_states > 0.5)
            self.grid_variants[replace_mask] = neighbor_variants[replace_mask]
            self.cell_state[replace_mask] = 0.8  # Reset newly divided cell state

    def run(self, steps=20, selection_pressure=0.5, competition_weight=0.2):
        for _ in range(steps):
            self.step(selection_pressure, competition_weight)
            
        # Post-selection sequencing counts & log2 enrichment scores (MAVE functional score)
        final_counts = self._count_variants()
        
        # Add pseudocount of 1 to prevent division by zero
        freq_initial = (self.initial_counts + 1) / np.sum(self.initial_counts + 1)
        freq_final = (final_counts + 1) / np.sum(final_counts + 1)
        
        wt_log_ratio = np.log2(freq_final[0] / freq_initial[0])
        enrichment_scores = np.log2(freq_final / freq_initial) - wt_log_ratio
        
        return enrichment_scores

# --- Execution Example ---
if __name__ == "__main__":
    sim = MAVEParallelCellularSim(grid_size=120, num_variants=20)
    estimated_scores = sim.run(steps=25, selection_pressure=0.4, competition_weight=0.15)
    
    print(f"{'Variant':<10} | {'True Effect':<12} | {'MAVE Score (Log2)':<18}")
    print("-" * 45)
    for v in range(10):
        label = "WT (0)" if v == 0 else f"Var_{v}"
        print(f"{label:<10} | {sim.true_effects[v]:>11.3f} | {estimated_scores[v]:>17.3f}")
