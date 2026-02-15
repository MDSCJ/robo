import pybullet as p
import time
import math
import heapq
import numpy as np
from typing import List, Tuple, Optional
from simulation_layer import SimulationLayer
from particle_filter import ParticleFilter

# --- CONFIGURATION (TURBO MODE) ---
MAP_FILE = "maze_realistic.txt"

# A Zig-Zag Mission
JOBS_LIST = [
    (1, 1),    # Start
    (1, 18),   # Goal 1: Top Right
    (8, 1),    # Goal 2: Bottom Left
    (1, 1),   # Goal 3: end
]

# Human Obstacle Settings
HUMAN_POSITIONS = [(1, 10), (5, 5), (8, 8)]
HUMAN_SPAWN_JOB_INDEX = 0     
SAFE_DISTANCE = 0.6           

# --- SPEED SETTINGS (FAST) ---
MOVE_SPEED = 1.2              # Reduced from 2.5 for better control
TURN_SPEED = 4.0              # Reduced from 5.0 for stability
OBSTACLE_FORCE = 1.0          # Stronger avoidance for higher speeds

# Navigation Thresholds
DIST_THRESH = 0.8             # Larger acceptance radius for high speed
ANGLE_THRESH = 0.3            # Less picky about exact angle
MAX_RANGE = 10.0              

# Lidar / PF Settings
NUM_PARTICLES = 500
NUM_RAYS = 32
SCAN_PERIOD = 0.05            # Scan twice as often (0.05s) to catch walls fast

class AStarPlanner:
    def __init__(self, map_file: str):
        self.grid = self._load_map(map_file)
        self.rows = len(self.grid)
        self.cols = len(self.grid[0]) if self.rows > 0 else 0

    def _load_map(self, filename: str) -> List[List[int]]:
        with open(filename, 'r') as f:
            return [[int(char) for char in line.strip()] for line in f if line.strip()]

    def set_obstacle(self, r: int, c: int):
        """Dynamically adds a wall to the grid."""
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self.grid[r][c] = 1
            print(f"PLANNER: Marked obstacle at ({r}, {c})")

    def heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def get_neighbors(self, node: Tuple[int, int]) -> List[Tuple[int, int]]:
        # 4-connectivity
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        neighbors = []
        for dr, dc in directions:
            nr, nc = node[0] + dr, node[1] + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and self.grid[nr][nc] == 0:
                neighbors.append((nr, nc))
        return neighbors

    def find_nearest_free(self, start: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """Finds the nearest free cell to the given start point using BFS."""
        if not self.grid: return None
        if self._is_free(start): return start

        queue = [start]
        visited = {start}
        
        while queue:
            current = queue.pop(0)
            if self._is_free(current):
                return current
            
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
                nr, nc = current[0] + dr, current[1] + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append((nr, nc))
                    
        return None

    def _is_free(self, node):
        r, c = node
        return 0 <= r < self.rows and 0 <= c < self.cols and self.grid[r][c] == 0

    def plan(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        if not self.grid: return None
        
        # Check Goal
        if self.grid[goal[0]][goal[1]] == 1:
             print("Goal is inside an obstacle!")
             return None
             
        # Check Start (Robustness)
        actual_start = start
        if self.grid[start[0]][start[1]] == 1:
            print(f"Start {start} is in obstacle! Searching for nearest free...")
            nearest = self.find_nearest_free(start)
            if nearest:
                print(f"  -> Found new start: {nearest}")
                actual_start = nearest
            else:
                print("  -> Could not find any free start!")
                return None
            
        start = actual_start

        close_set = set()
        came_from = {}
        gscore = {start: 0}
        fscore = {start: self.heuristic(start, goal)}
        oheap = []
        heapq.heappush(oheap, (fscore[start], start))

        while oheap:
            current = heapq.heappop(oheap)[1]

            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1]

            close_set.add(current)
            for neighbor in self.get_neighbors(current):
                tentative_g = gscore[current] + 1
                if tentative_g < gscore.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    gscore[neighbor] = tentative_g
                    fscore[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(oheap, (fscore[neighbor], neighbor))
        return None

class Phase6Integrated:
    def __init__(self):
        self.sim = SimulationLayer(MAP_FILE, gui_mode=True)
        self.planner = AStarPlanner(MAP_FILE)
        
        start_x, start_y, start_theta = self.sim.get_ground_truth_pose()
        self.pf = ParticleFilter(NUM_PARTICLES, self.sim.grid,
                                 start_pose=(start_x, start_y, start_theta))
        
        self.human_ids = []
        self.humans_spawned = False
        self.human_grid_positions = HUMAN_POSITIONS
        self.blocked_paths = set()

        self.avoiding_obstacle = False
        self.avoid_direction = 1 # 1 for Left, -1 for Right

        self.last_scan = None

    def spawn_humans(self):
        if not self.humans_spawned:
            self.humans_spawned = True
            for pos_grid in self.human_grid_positions:
                hx = pos_grid[0] + 0.5
                hy = pos_grid[1] + 0.5
                pos = [hx, hy, 0.4]

                col_shape = p.createCollisionShape(
                    p.GEOM_BOX, halfExtents=[0.4, 0.4, 0.4])
                vis_shape = p.createVisualShape(
                    p.GEOM_BOX,
                    halfExtents=[0.4, 0.4, 0.4],
                    rgbaColor=[1, 0, 0, 1])

                hid = p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=col_shape,
                    baseVisualShapeIndex=vis_shape,
                    basePosition=pos)
                
                self.human_ids.append(hid)
                print(f"HUMAN SPAWNED at grid {pos_grid}")

    def run(self):
        job_idx = 1
        current_goal = JOBS_LIST[job_idx]

        path = self.planner.plan(JOBS_LIST[0], current_goal)
        if not path:
            print("No initial path!")
            return

        path_idx = 0
        target_x = path[path_idx][0] + 0.5
        target_y = path[path_idx][1] + 0.5

        last_scan_time = 0
        v, w = 0.0, 0.0
        start_time = time.time()

        print("Starting Phase 6 - Multi-Human Dynamic Replanning...")

        try:
            while True:
                current_time = time.time() - start_time
                self.sim.step()

                # ================= LOCALIZATION =================
                # Use ACTUAL velocity (Odometry) for prediction, not commanded
                odo_v, odo_w = self.sim.get_odometry()
                self.pf.predict(odo_v, odo_w, self.sim.time_step)

                if current_time - last_scan_time >= SCAN_PERIOD:
                    self.last_scan = self.sim.get_scan(
                        NUM_RAYS, max_range=MAX_RANGE)
                    self.pf.update(self.last_scan, NUM_RAYS,
                                   max_range=MAX_RANGE)
                    self.pf.resample()
                    last_scan_time = current_time

                ex, ey, etheta = self.pf.get_estimated_pose()
                
                # --- DEBUG: Monitor Divergence ---
                gx, gy, gtheta = self.sim.get_ground_truth_pose()
                dist_err = math.hypot(gx - ex, gy - ey)
                if dist_err > 1.0:
                    print(f"WARNING: High Localization Error: {dist_err:.2f}m")
                    print(f"  GT: ({gx:.2f}, {gy:.2f})  Est: ({ex:.2f}, {ey:.2f})")
                # ---------------------------------

                # ================= HUMAN SPAWN =================
                if job_idx == HUMAN_SPAWN_JOB_INDEX:
                    self.spawn_humans()

                # ================= HUMAN BLOCK CHECK =================
                if self.humans_spawned:
                    # Check ALL humans
                    for h_pos in self.human_grid_positions:
                        if h_pos in self.blocked_paths:
                            continue # Already handled

                        hx_center = h_pos[0] + 0.5
                        hy_center = h_pos[1] + 0.5
                        dist_to_human = math.hypot(ex - hx_center, ey - hy_center)

                        if dist_to_human < SAFE_DISTANCE:
                            print(f"!!! HUMAN DETECTED at {h_pos} ({dist_to_human:.2f}m) !!!")
                            print("Replanning...")

                            v, w = 0.0, 0.0
                            self.sim.move_robot(0, 0)

                            self.planner.set_obstacle(h_pos[0], h_pos[1])
                            self.blocked_paths.add(h_pos)

                            curr_grid = (int(ex), int(ey))
                            new_path = self.planner.plan(curr_grid, current_goal)

                            if new_path:
                                path = new_path
                                path_idx = 0
                                target_x = path[0][0] + 0.5
                                target_y = path[0][1] + 0.5
                                # Break out of human loop to restart navigation loop with new path
                                break 
                            else:
                                print("No path found!")
                                return # Exit run loop

                # ================= OBSTACLE AVOIDANCE (SMART) =================
                if self.last_scan is not None:
                    num = len(self.last_scan)
                    front_idx = num // 2  # Approx index 16 for 32 rays
                    
                    # sectors
                    front_sector = self.last_scan[front_idx - 2 : front_idx + 3] # +/- 22 deg
                    min_front = np.min(front_sector)
                    
                    # Hysteresis Thresholds
                    ENTER_AVOID_DIST = 0.8
                    EXIT_AVOID_DIST = 1.0
                    
                    if not self.avoiding_obstacle:
                        if min_front < ENTER_AVOID_DIST:
                            print(f"OBSTACLE DETECTED ({min_front:.2f}m) -> Engaging Evasion")
                            self.avoiding_obstacle = True
                            
                            # Smart Direction: Turn to the more open side
                            # Right: indices 8 to 15 (-90 to 0)
                            # Left: indices 17 to 24 (0 to +90)
                            right_sector = self.last_scan[8:16]
                            left_sector = self.last_scan[17:25]
                            
                            if np.mean(left_sector) > np.mean(right_sector):
                                self.avoid_direction = 1 # Turn Left
                                print("   -> Choosing LEFT")
                            else:
                                self.avoid_direction = -1 # Turn Right
                                print("   -> Choosing RIGHT")
                                
                    else:
                        # Already avoiding
                        if min_front > EXIT_AVOID_DIST:
                            print(f"Path Clear ({min_front:.2f}m) -> Resuming Navigation")
                            self.avoiding_obstacle = False
                        else:
                            # Keep turning
                            v = 0.0
                            w = TURN_SPEED * self.avoid_direction
                            self.sim.move_robot(v, w)
                            continue

                # If we are avoiding, skip navigation command
                if self.avoiding_obstacle:
                     v = 0.0
                     w = TURN_SPEED * self.avoid_direction
                     self.sim.move_robot(v, w)
                     continue

                # ================= NAVIGATION =================
                dx = target_x - ex
                dy = target_y - ey

                dist_to_target = math.hypot(dx, dy)
                target_angle = math.atan2(dy, dx)

                angle_diff = (target_angle - etheta + math.pi) % \
                             (2 * math.pi) - math.pi

                if dist_to_target < DIST_THRESH:
                    path_idx += 1

                    if path_idx >= len(path):
                        print(f"Reached Job {job_idx}!")
                        job_idx += 1

                        if job_idx >= len(JOBS_LIST):
                            print("ALL JOBS DONE. Exiting.")
                            break
                        
                        # Plan to next job
                        current_goal = JOBS_LIST[job_idx]
                        curr_grid = (int(ex), int(ey))
                        
                        # Retry logic for planner
                        path = self.planner.plan(curr_grid, current_goal)
                        
                        if not path:
                            print(f"Cannot reach next job {current_goal} from {curr_grid}! Exiting.")
                            print("Planner failed. Map might be blocked. Exiting.")
                            break
                        
                        path_idx = 0

                    target_x = path[path_idx][0] + 0.5
                    target_y = path[path_idx][1] + 0.5

                else:
                    if abs(angle_diff) > ANGLE_THRESH:
                        v = 0.5 # Moving turn to avoid bumping
                        w = TURN_SPEED if angle_diff > 0 else -TURN_SPEED
                    else:
                        v = MOVE_SPEED
                        w = angle_diff * 2.0

                    self.sim.move_robot(v, w)

        except KeyboardInterrupt:
            print("Stopped by User.")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"CRASH: {e}")
        finally:
            print(f"EXITING at Pose: ({self.pf.get_estimated_pose()})")
            time.sleep(1) # Give time to read
            self.sim.close()


if __name__ == "__main__":
    sim = Phase6Integrated()
    sim.run()