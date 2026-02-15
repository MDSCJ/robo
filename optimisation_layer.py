import pandas as pd
import numpy as np
import time
from simulation_layer import SimulationLayer
from particle_filter import ParticleFilter
from generate_map import generate_map

# Auto-generate map
generate_map()

class ExperimentRunner:
    """
    Executes a single experiment run with given parameters.
    """
    def __init__(self, params: dict):
        self.params = params
        self.map_file = "maze_realistic.txt"
        self.sim = SimulationLayer(self.map_file, gui_mode=False) # Direct mode for speed
        
        # Load map for PF
        with open(self.map_file, 'r') as f:
            grid = [[int(char) for char in line.strip()] for line in f if line.strip()]
            
        start_x, start_y, start_theta = self.sim.get_ground_truth_pose()
        self.pf = ParticleFilter(num_particles=params.get('num_particles', 100), map_grid=grid, start_pose=(start_x, start_y, start_theta))
        
        self.logs = []

    def run(self):
        """Runs the fixed motion scenario."""
        # Scenario: Straight -> Turn -> Curve
        # Duration: ~45s
        
        start_time = time.time()
        max_duration = 30.0 # Limit for speed
        
        scan_period = self.params.get('scan_period', 1.0)
        last_scan_time = 0
        
        dt = 1/240.0
        
        try:
            while time.time() - start_time < max_duration:
                current_time = time.time() - start_time
                
                # --- Motion Command ---
                if current_time < 5.0:
                    v, w = 1.0, 0.0 # Straight
                elif current_time < 7.0:
                    v, w = 0.0, 2.87 # Turn 90 deg (approx)
                else:
                    v, w = 1.0, 0.5 # Curve
                
                self.sim.move_robot(v, w)
                self.sim.step()
                
                # --- PF Predict ---
                # Use ACTUAL velocity (Odometry) for prediction
                odo_v, odo_w = self.sim.get_odometry()
                self.pf.predict(odo_v, odo_w, dt)
                
                # --- PF Update (Sensor) ---
                if current_time - last_scan_time > scan_period:
                    real_scan = self.sim.get_scan(self.params.get('num_rays', 8))
                    self.pf.update(real_scan, self.params.get('num_rays', 8))
                    self.pf.resample()
                    last_scan_time = current_time
                
                # --- Logging ---
                rx, ry, rtheta = self.sim.get_ground_truth_pose()
                ex, ey, etheta = self.pf.get_estimated_pose()
                error = np.sqrt((rx-ex)**2 + (ry-ey)**2)
                
                self.logs.append({
                    'time': current_time,
                    'true_x': rx, 'true_y': ry, 
                    'est_x': ex, 'est_y': ey,
                    'error': error
                })
                
        finally:
            self.sim.close()
            
        # Save logs
        df = pd.DataFrame(self.logs)
        df.to_csv("pf.csv", index=False)
        return df['error'].mean() # Return RMSE logic

class EvolutionaryOptimizer:
    """
    Optimizes Simulation/PF parameters.
    """
    def __init__(self):
        self.population = [] # List of param dicts
        self.generation = 0
        
    def generate_initial_population(self, size=5):
        for _ in range(size):
            individual = {
                'num_particles': np.random.randint(50, 400),
                'scan_period': np.random.uniform(0.1, 2.0),
                'num_rays': np.random.choice([8, 16, 24, 32])
            }
            self.population.append(individual)
            
    def evaluate(self):
        results = []
        for ind in self.population:
            print(f"Evaluating: {ind}")
            runner = ExperimentRunner(ind)
            rmse = runner.run()
            results.append((ind, rmse))
            print(f"RMSE: {rmse}")
        return sorted(results, key=lambda x: x[1])

if __name__ == "__main__":
    params = {'num_particles': 100, 'scan_period': 0.5, 'num_rays': 16}
    runner = ExperimentRunner(params)
    print("Running Single Experiment...")
    rmse = runner.run()
    print(f"Final RMSE: {rmse}")
