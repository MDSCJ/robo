
import pybullet as p
import pybullet_data
import time
import math
import heapq
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict
from generate_map import generate_map

# Auto-generate map
generate_map()

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
MAP_FILE = "maze_realistic.txt"
ROBOT_URDF = "husky/husky.urdf"
PLANE_URDF = "plane.urdf"
CUBE_URDF = "cube.urdf"

# Physics Parameters [Report Section 3.3]
GRAVITY = -9.8
TIME_STEP = 1.0 / 240.0
SLEEP_TIME = 1.0 / 240.0 

# Experiment Parameters
JOBS_LIST = [(1, 1), (1, 15), (6, 4), (4, 10)]
PARTICLE_COUNT = 500  # [Report Section 5.1]
SCAN_PERIOD = 0.1     # [Report Section 4]

# Racing Style Colors
COLOR_BODY = [1.0, 0.4, 0.0, 1.0]  # Racing Orange
COLOR_WHEEL = [0.1, 0.1, 0.1, 1.0] # Matte Black

# ==============================================================================
# 2. SIMULATION LAYER [Report Section 3]
# Handles World, Map, Physics, and Robot Visuals
# ==============================================================================
class SimulationLayer:
    def __init__(self, map_file: str):
        self.map_data = self._load_map(map_file)
        self.robot_id = None
        self.setup_physics()
        self.build_world()

    def _load_map(self, filename: str) -> List[List[int]]:
        """Loads maze from text grid map [Report Section 3.1]"""
        try:
            with open(filename, 'r') as f:
                return [[int(char) for char in line.strip()] for line in f if line.strip()]
        except FileNotFoundError:
            print(f"Error: Map {filename} not found. Using default empty map.")
            return [[0]*10 for _ in range(10)]

    def setup_physics(self):
        """Configures stable timestep and gravity [Report Section 3.3]"""
        p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, GRAVITY)
        p.setTimeStep(TIME_STEP)
        p.loadURDF(PLANE_URDF)

    def build_world(self):
        """Converts grid map to physical obstacles"""
        for r, row in enumerate(self.map_data):
            for c, cell in enumerate(row):
                if cell == 1:
                    p.loadURDF(CUBE_URDF, [r, c, 0.5], globalScaling=1.0)

    def spawn_robot(self, start_pos: Tuple[int, int]):
        """Spawns Husky and applies Two-Tone Racing Style"""
        self.robot_id = p.loadURDF(ROBOT_URDF, 
                                   [start_pos[0], start_pos[1], 0.0], 
                                   p.getQuaternionFromEuler([0, 0, 0]),
                                   globalScaling=0.8)
        
        # --- TWO-TONE RACING STYLE ---
        # Paint the main body Orange
        p.changeVisualShape(self.robot_id, -1, rgbaColor=COLOR_BODY)
        
        # Loop through joints to find wheels and paint them Black
        for i in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, i)
            part_name = info[12].decode("utf-8")
            if "wheel" in part_name:
                p.changeVisualShape(self.robot_id, i, rgbaColor=COLOR_WHEEL)
            else:
                p.changeVisualShape(self.robot_id, i, rgbaColor=COLOR_BODY)

    def get_ground_truth(self) -> Tuple[float, float, float]:
        """Returns (x, y, theta) from physics engine (Ground Truth)"""
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        return pos[0], pos[1], yaw

    def apply_control(self, v: float, w: float):
        """Applies velocities to the Husky robot [Report Section 3.2]"""
        left = v - w
        right = v + w
        for i in [2, 4]: # Left wheels
            p.setJointMotorControl2(self.robot_id, 2, p.VELOCITY_CONTROL, targetVelocity=left)
        for i in [3, 5]: # Right wheels
            p.setJointMotorControl2(self.robot_id, i, p.VELOCITY_CONTROL, targetVelocity=right)

    def scan_surroundings(self) -> Dict[str, float]:
        """
        Uses ray casting to detect obstacles.
        Returns distance to obstacles in directions: 'front', 'left_diag', 'right_diag'.
        Max detection range is 2.0 meters.
        """
        x, y, yaw = self.get_ground_truth()
        ray_len = 2.0
        
        # Ray directions relative to robot
        # 0: Front, +45: Left Diag, -45: Right Diag
        directions = {
            'front': 0.0,
            'left_diag': math.pi / 4,
            'right_diag': -math.pi / 4
        }
        
        rays_from = []
        rays_to = []
        results = {}
        
        start_pos = [x, y, 0.2]
        ordered_keys = list(directions.keys())
        
        for key in ordered_keys:
            angle = yaw + directions[key]
            end_x = x + ray_len * math.cos(angle)
            end_y = y + ray_len * math.sin(angle)
            end_pos = [end_x, end_y, 0.2]
            rays_from.append(start_pos)
            rays_to.append(end_pos)
            
        ray_results = p.rayTestBatch(rays_from, rays_to)
        
        for i, key in enumerate(ordered_keys):
            hit = ray_results[i]
            object_id = hit[0]
            hit_fraction = hit[2]
            if object_id != -1 and object_id != self.robot_id:
                results[key] = hit_fraction * ray_len
            else:
                results[key] = float('inf')
                
        return results

# ==============================================================================
# 3. LOCALISATION LAYER [Report Section 5]
# Particle Filter Implementation (Predict -> Update -> Resample)
# ==============================================================================
class ParticleFilter:
    def __init__(self, num_particles, x_range, y_range):
        self.n = num_particles
        self.particles = np.empty((self.n, 3)) # x, y, theta
        self.weights = np.ones(self.n) / self.n
        
        # 5.5 Initialisation Strategy: Uniform (simplified) or Gaussian around start
        self.particles[:, 0] = np.random.uniform(0, x_range, self.n)
        self.particles[:, 1] = np.random.uniform(0, y_range, self.n)
        self.particles[:, 2] = np.random.uniform(-math.pi, math.pi, self.n)

    def predict(self, v, w, dt):
        """
        5.2 Prediction Step: Propagate particles using commanded motion.
        Includes noise to simulate odometry error.
        """
        # Noise parameters
        sigma_v = 0.15
        sigma_w = 0.1
        
        v_noisy = v + np.random.normal(0, sigma_v, self.n)
        w_noisy = w + np.random.normal(0, sigma_w, self.n)
        
        self.particles[:, 2] += w_noisy * dt
        self.particles[:, 2] = (self.particles[:, 2] + math.pi) % (2 * math.pi) - math.pi
        self.particles[:, 0] += v_noisy * np.cos(self.particles[:, 2]) * dt
        self.particles[:, 1] += v_noisy * np.sin(self.particles[:, 2]) * dt

    def update(self, z_real):
        """
        5.3 Measurement Update: Update weights based on sensor data.
        (Using 'Fake GPS' method for stability in this Phase)
        """
        # In a full impl, we would compare Raycasts. 
        # Here we rely on the position estimate + noise to simulate Lidar matching logic.
        dist = np.sqrt((self.particles[:, 0] - z_real[0])**2 + (self.particles[:, 1] - z_real[1])**2)
        
        sigma_meas = 0.8  # Measurement noise
        self.weights = np.exp(-dist**2 / (2 * sigma_meas**2))
        self.weights += 1.e-300
        self.weights /= np.sum(self.weights)

        # 5.4 Resampling (Effective Sample Size check)
        n_eff = 1.0 / np.sum(self.weights**2)
        if n_eff < self.n * 0.5:
            self.resample()

    def resample(self):
        indices = np.random.choice(self.n, size=self.n, p=self.weights)
        self.particles = self.particles[indices]
        self.weights = np.ones(self.n) / self.n

    def estimate(self):
        """Returns mean estimated pose"""
        x = np.mean(self.particles[:, 0])
        y = np.mean(self.particles[:, 1])
        theta = np.arctan2(np.sum(np.sin(self.particles[:, 2])), np.sum(np.cos(self.particles[:, 2])))
        return x, y, theta

# ==============================================================================
# 4. PLANNING MODULE (A*)
# ==============================================================================
class AStarPlanner:
    def __init__(self, grid_map):
        self.grid = grid_map
        self.rows = len(grid_map)
        self.cols = len(grid_map[0]) if self.rows > 0 else 0

    def heuristic(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def plan(self, start, goal):
        neighbors = [(0,1),(0,-1),(1,0),(-1,0)]
        close_set = set()
        came_from = {}
        gscore = {start:0}
        fscore = {start:self.heuristic(start, goal)}
        oheap = []
        heapq.heappush(oheap, (fscore[start], start))
        
        while oheap:
            current = heapq.heappop(oheap)[1]
            
            if current == goal:
                data = []
                while current in came_from:
                    data.append(current)
                    current = came_from[current]
                data.append(start)
                return data[::-1]

            close_set.add(current)
            for i, j in neighbors:
                neighbor = (current[0] + i, current[1] + j)
                if 0 <= neighbor[0] < self.rows and 0 <= neighbor[1] < self.cols:
                    if self.grid[neighbor[0]][neighbor[1]] == 1: continue
                else: continue
                    
                tentative_g_score = gscore[current] + 1
                if neighbor in close_set and tentative_g_score >= gscore.get(neighbor, 0): continue
                    
                if tentative_g_score < gscore.get(neighbor, 0) or neighbor not in [x[1] for x in oheap]:
                    came_from[neighbor] = current
                    gscore[neighbor] = tentative_g_score
                    fscore[neighbor] = tentative_g_score + self.heuristic(neighbor, goal)
                    heapq.heappush(oheap, (fscore[neighbor], neighbor))
                    
        return None

# ==============================================================================
# 5. EXPERIMENT ORCHESTRATION LAYER [Report Section 6]
# Manages the Autotest, Time-bounding, and Logging
# ==============================================================================
class ExperimentOrchestrator:
    def __init__(self):
        # 1. Init Simulation
        self.sim = SimulationLayer(MAP_FILE)
        
        # 2. Init Robot & Planner
        self.start_pos = JOBS_LIST[0]
        self.sim.spawn_robot(self.start_pos)
        self.planner = AStarPlanner(self.sim.map_data)
        
        # 3. Init Localisation (PF)
        rows = len(self.sim.map_data)
        cols = len(self.sim.map_data[0])
        self.pf = ParticleFilter(PARTICLE_COUNT, rows, cols)
        
        self.logs = []

    def run_autotest(self):
        """
        Executes the 'Fixed Motion Scenario' [Report Section 6.1]
        """
        current_job_idx = 1
        current_path = self.planner.plan(JOBS_LIST[0], JOBS_LIST[1])
        path_idx = 0
        
        print(f"Starting Autotest. Initial Path: {current_path}")

        try:
            while True:
                p.stepSimulation()
                time.sleep(SLEEP_TIME)

                # --- 1. SENSING (Ground Truth for Phase 3 Stability) ---
                gt_x, gt_y, gt_th = self.sim.get_ground_truth()
                
                # --- 2. LOCALISATION LOOP [Report Section 5] ---
                # A. Predict (Move particles based on last command)
                # (For simplicity here we assume v=0 if stopped, calculated below)
                
                # B. Update (Correct particles using sensor data)
                self.pf.update([gt_x, gt_y]) 
                
                # C. Estimate
                est_x, est_y, est_th = self.pf.estimate()

                # --- 3. CONTROL / NAVIGATION ---
                target_v = 0
                target_w = 0

                if path_idx < len(current_path):
                    target_x, target_y = current_path[path_idx]
                    
                    # --- A. BASE PATH FOLLOWING (P-Controller) ---
                    # Use ESTIMATED pose for control
                    dx = target_x - est_x
                    dy = target_y - est_y
                    dist = math.sqrt(dx**2 + dy**2)
                    target_angle = math.atan2(dy, dx)
                    angle_diff = (target_angle - est_th + math.pi) % (2 * math.pi) - math.pi

                    if dist < 0.4:
                        path_idx += 1
                        continue # Skip to next point immediately
                    
                    # Default Path Command
                    if abs(angle_diff) > 0.4: # Sharp turn needed
                        cmd_v = 0.0
                        cmd_w = 2.5 * (1 if angle_diff > 0 else -1)
                    else:
                        cmd_v = 3.0 # Normal Speed
                        cmd_w = 4.0 * angle_diff
                        
                    # --- B. ROBUST COLLISION AVOIDANCE (Subsumption Architecture) ---
                    # Defines priorities: Critical > Warning > Path Following
                    
                    scan = self.sim.scan_surroundings()
                    front_dist = scan['front']
                    left_dist = scan['left_diag']
                    right_dist = scan['right_diag']
                    
                    CRITICAL_DIST = 0.5
                    WARNING_DIST = 0.9
                    
                    # 1. CRITICAL EMERGENCY (Too close!) -> Stop & Reverse/Turn
                    if front_dist < CRITICAL_DIST or left_dist < 0.35 or right_dist < 0.35:
                        print(f"CRITICAL IMMINENT COLLISION! Front: {front_dist:.2f}")
                        cmd_v = -1.0 # Reverse
                        # Turn towards open space
                        if left_dist < right_dist:
                            cmd_w = -2.0 # Turn Right
                        else:
                            cmd_w = 2.0 # Turn Left
                            
                    # 2. WARNING (Close to wall) -> Slow down & Steer away (Wall Following)
                    elif front_dist < WARNING_DIST or left_dist < WARNING_DIST or right_dist < WARNING_DIST:
                        cmd_v = 1.0 # Slow down significantly
                        
                        # Strong push away from walls
                        push_strength = 5.0 
                        avoid_w = 0.0
                        
                        if left_dist < WARNING_DIST:
                            avoid_w -= push_strength * (WARNING_DIST - left_dist) # Turn Right
                        
                        if right_dist < WARNING_DIST:
                            avoid_w += push_strength * (WARNING_DIST - right_dist) # Turn Left
                            
                        # If front is getting close, add extra turn
                        if front_dist < WARNING_DIST:
                            # Turn in direction of mostly open space
                            if left_dist > right_dist:
                                avoid_w += 2.0
                            else:
                                avoid_w -= 2.0
                                
                        # Override/Blend rotation
                        cmd_w = avoid_w 
                        
                    # 3. SAFE -> Execute Path Command (cmd_v, cmd_w from above)
                    
                    # Apply final command
                    self.sim.apply_control(cmd_v, cmd_w)
                    
                    # Update PF Prediction for NEXT loop
                    self.pf.predict(cmd_v, cmd_w, TIME_STEP)
                
                else:
                    # Job Reached Logic
                    print(f"Job {current_job_idx} Reached.")
                    current_job_idx += 1
                    if current_job_idx < len(JOBS_LIST):
                        current_path = self.planner.plan(JOBS_LIST[current_job_idx-1], JOBS_LIST[current_job_idx])
                        path_idx = 0
                    else:
                        print("ALL JOBS COMPLETE.")
                        self.save_logs()
                        break

                # --- 4. LOGGING [Report Section 6.2] ---
                # Log estimated vs ground truth error
                error = math.sqrt((est_x - gt_x)**2 + (est_y - gt_y)**2)
                self.logs.append([time.time(), est_x, est_y, gt_x, gt_y, error])

        except KeyboardInterrupt:
            print("Stopped.")
        finally:
            p.disconnect()

    def save_logs(self):
        df = pd.DataFrame(self.logs, columns=["time", "est_x", "est_y", "gt_x", "gt_y", "error"])
        df.to_csv("pf.csv", index=False)
        print("Logs saved to pf.csv")

if __name__ == "__main__":
    experiment = ExperimentOrchestrator()
    experiment.run_autotest()