import pybullet as p
import pybullet_data
import time
import math
import heapq
import pandas as pd
from typing import List, Tuple, Optional, Dict

# --- CONFIGURATION ---
MAP_FILE = "maze_realistic.txt"
ROBOT_URDF = "husky/husky.urdf"
PLANE_URDF = "plane.urdf"
CUBE_URDF = "cube.urdf"
GRAVITY = -9.8
TIME_STEP = 1.0 / 240.0
SLEEP_TIME = 1.0 / 240.0  # Real-time simulation
# SLEEP_TIME = 1.0 / 960.0 # Fast forward

# JOBS: Safe spots in the center of aisles
JOBS_LIST = [
    (1, 1),    # Start
    (1, 15),   # Goal 1 (Top Right)
    (6, 4),    # Goal 2 (Middle Room)
    (4, 10)    # Goal 3 (Center)
]

HUMAN_POS = (5, 4)
HUMAN_SPAWN_JOB_INDEX = 2
SAFE_DISTANCE = 1.2

class AStarPlanner:
    """Handles pathfinding logic using the A* algorithm."""
    
    def __init__(self, map_file: str):
        self.grid = self._load_map(map_file)
        self.rows = len(self.grid)
        self.cols = len(self.grid[0]) if self.rows > 0 else 0

    def _load_map(self, filename: str) -> List[List[int]]:
        """Loads the warehouse map from a text file."""
        try:
            with open(filename, 'r') as f:
                return [[int(char) for char in line.strip()] for line in f if line.strip()]
        except FileNotFoundError:
            print(f"Error: Map file '{filename}' not found.")
            return []

    def heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        """Manhattan distance heuristic."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def get_neighbors(self, node: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Returns valid walkable neighbors (up, down, left, right)."""
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        neighbors = []
        for r, c in directions:
            nr, nc = node[0] + r, node[1] + c
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                if self.grid[nr][nc] == 0:  # 0 is walkable path
                    neighbors.append((nr, nc))
        return neighbors

    def plan(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """Executes the A* algorithm to find the shortest path."""
        if not self.grid:
            return None
            
        close_set = set()
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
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
                return path[::-1] # Return reversed path

            close_set.add(current)
            
            for neighbor in self.get_neighbors(current):
                if neighbor in close_set:
                    continue
                    
                tentative_g_score = gscore[current] + 1
                
                if tentative_g_score < gscore.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    gscore[neighbor] = tentative_g_score
                    fscore[neighbor] = tentative_g_score + self.heuristic(neighbor, goal)
                    heapq.heappush(oheap, (fscore[neighbor], neighbor))
                    
        return None

class RoboController:
    """Manages robot movement and state."""
    
    def __init__(self, start_pos: Tuple[int, int]):
        self.robot_id = p.loadURDF(ROBOT_URDF, 
                                   [start_pos[0], start_pos[1], 0.0], 
                                   p.getQuaternionFromEuler([0, 0, 0]),
                                   globalScaling=0.8)
        self.pos = (0.0, 0.0)
        self.yaw = 0.0
        
        # Control Constants
        self.DIST_THRESHOLD = 0.4
        self.ANGLE_THRESHOLD = 0.1
        self.TURN_SPEED = 3.0
        self.MOVE_SPEED = 4.0

    def get_state(self) -> Tuple[float, float, float]:
        """Updates and returns the robot's current (x, y, yaw)."""
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        self.pos = (pos[0], pos[1])
        self.yaw = p.getEulerFromQuaternion(orn)[2]
        return self.pos[0], self.pos[1], self.yaw

    def stop(self):
        """Stops the robot."""
        self._set_velocity(0, 0)

    def move(self, left_vel: float, right_vel: float):
        """Sets the wheel velocities."""
        self._set_velocity(left_vel, right_vel)
        
    def _set_velocity(self, left: float, right: float):
        """Helper to set motor control."""
        p.setJointMotorControl2(self.robot_id, 2, p.VELOCITY_CONTROL, targetVelocity=left)
        p.setJointMotorControl2(self.robot_id, 4, p.VELOCITY_CONTROL, targetVelocity=left)
        p.setJointMotorControl2(self.robot_id, 3, p.VELOCITY_CONTROL, targetVelocity=right)
        p.setJointMotorControl2(self.robot_id, 5, p.VELOCITY_CONTROL, targetVelocity=right)

    def calculate_command(self, target_pos: Tuple[int, int]) -> Tuple[float, float, bool]:
        """
        Calculates wheel velocities to reach target.
        Returns: (left_wheel, right_wheel, reached_target)
        """
        x, y, yaw = self.get_state()
        target_x, target_y = target_pos
        
        dx = target_x - x
        dy = target_y - y
        dist = math.sqrt(dx**2 + dy**2)
        
        if dist < self.DIST_THRESHOLD:
            return 0, 0, True
            
        target_angle = math.atan2(dy, dx)
        angle_diff = (target_angle - yaw + math.pi) % (2 * math.pi) - math.pi
        
        left_wheel = 0
        right_wheel = 0
        
        # Simple Proportional-like Controller logic
        if abs(angle_diff) > self.ANGLE_THRESHOLD:
            # Turn in place
            if angle_diff > 0:
                left_wheel = -self.TURN_SPEED
                right_wheel = self.TURN_SPEED
            else:
                left_wheel = self.TURN_SPEED
                right_wheel = -self.TURN_SPEED
        else:
            # Drive forward
            left_wheel = self.MOVE_SPEED
            right_wheel = self.MOVE_SPEED
            
        return left_wheel, right_wheel, False

class WarehouseSimulation:
    """Main simulation class."""
    
    def __init__(self):
        self.planner = AStarPlanner(MAP_FILE)
        self.robot: Optional[RoboController] = None
        self.logs = []
        self.human_spawned = False
        self.human_id = None
        
        self.setup_pybullet()
        
    def setup_pybullet(self):
        p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, GRAVITY)
        p.loadURDF(PLANE_URDF)
        
        # Draw Map
        self._draw_map()
        
        # Spawn Robot
        start_pos = JOBS_LIST[0]
        self.robot = RoboController(start_pos)

    def _draw_map(self):
        for r, row in enumerate(self.planner.grid):
            for c, cell in enumerate(row):
                if cell == 1:
                    p.loadURDF(CUBE_URDF, [r, c, 0.5], globalScaling=1.0)

    def spawn_human(self):
        if not self.human_spawned:
            pos = [HUMAN_POS[0], HUMAN_POS[1], 0.5]
            self.human_id = p.loadURDF(CUBE_URDF, pos, globalScaling=0.8)
            p.changeVisualShape(self.human_id, -1, rgbaColor=[1, 0, 0, 1])
            print(f"WARNING: Human Obstacle Detected at {HUMAN_POS}!")
            self.human_spawned = True

    def check_safety(self) -> bool:
        if self.human_spawned:
            rx, ry, _ = self.robot.get_state()
            hx, hy = HUMAN_POS
            dist = math.sqrt((rx - hx)**2 + (ry - hy)**2)
            if dist < SAFE_DISTANCE:
                return False
        return True

    def run(self):
        current_job_idx = 1
        path_idx = 0
        
        # Initial Path
        current_path = self.planner.plan(JOBS_LIST[0], JOBS_LIST[1])
        if not current_path:
            print("Error: Could not find initial path.")
            return

        print(f"Starting Mission! Path: {current_path}")

        try:
            while True:
                p.stepSimulation()
                time.sleep(SLEEP_TIME)
                
                # --- Update State ---
                rx, ry, _ = self.robot.get_state()
                self.logs.append([time.time(), rx, ry])
                
                # --- Logic Checks ---
                if current_job_idx == HUMAN_SPAWN_JOB_INDEX:
                    self.spawn_human()
                    
                is_safe = self.check_safety()
                
                if not is_safe:
                    print("OBSTACLE CLOSE! Emergency Stop.")
                    self.robot.stop()
                    continue
                
                # --- Navigation ---
                if path_idx < len(current_path):
                    target = current_path[path_idx]
                    left, right, reached = self.robot.calculate_command(target)
                    
                    if reached:
                        path_idx += 1
                        self.robot.stop() # Momentary stop/check
                    else:
                        self.robot.move(left, right)
                else:
                    # Reached destination logic
                    print(f"Job {current_job_idx} Reached: {JOBS_LIST[current_job_idx]}")
                    current_job_idx += 1
                    
                    if current_job_idx < len(JOBS_LIST):
                        start_node = JOBS_LIST[current_job_idx-1]
                        end_node = JOBS_LIST[current_job_idx]
                        current_path = self.planner.plan(start_node, end_node)
                        path_idx = 0
                        
                        if not current_path:
                            print(f"CRITICAL ERROR: No path found for Job {current_job_idx}.")
                            break
                        print(f"Moving to Job {current_job_idx}...")
                    else:
                        print("ALL JOBS COMPLETE.")
                        pd.DataFrame(self.logs, columns=["time", "x", "y"]).to_csv("robot_logs.csv")
                        self.robot.stop()
                        break
                        
        except KeyboardInterrupt:
            print("Simulation stopped by user.")
        finally:
            p.disconnect()

if __name__ == "__main__":
    sim = WarehouseSimulation()
    sim.run()