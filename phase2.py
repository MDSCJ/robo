import pybullet as p
import pybullet_data
import time
import math
import heapq
import numpy as np

# Import your new brain
from particle_filter import ParticleFilter

# --- CONFIGURATION ---
MAP_FILE = "maze_realistic.txt"
START_POS = (1, 1)    # (Row, Col)
GOAL_POS = (8, 18)    # (Row, Col) - Updated for bigger map
PARTICLE_COUNT = 500

# --- 1. MAP LOADER ---
def load_map(filename):
    with open(filename, 'r') as f:
        # Convert '0'/'1' text into integers
        return [[int(char) for char in line.strip()] for line in f if line.strip()]

WAREHOUSE_MAP = load_map(MAP_FILE)

# --- 2. A* PLANNER ---
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(array, start, goal):
    neighbors = [(0,1),(0,-1),(1,0),(-1,0)]
    close_set = set()
    came_from = {}
    gscore = {start:0}
    fscore = {start:heuristic(start, goal)}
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
            # Check bounds and walls
            if 0 <= neighbor[0] < len(array) and 0 <= neighbor[1] < len(array[0]):
                if array[neighbor[0]][neighbor[1]] == 1: continue
            else: continue
                
            tentative_g_score = gscore[current] + 1
            if neighbor in close_set and tentative_g_score >= gscore.get(neighbor, 0): continue
                
            if tentative_g_score < gscore.get(neighbor, 0) or neighbor not in [i[1]for i in oheap]:
                came_from[neighbor] = current
                gscore[neighbor] = tentative_g_score
                fscore[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                heapq.heappush(oheap, (fscore[neighbor], neighbor))
    return []

# --- 3. SIMULATION SETUP ---
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)
p.loadURDF("plane.urdf")

# Draw Map
for r, row in enumerate(WAREHOUSE_MAP):
    for c, cell in enumerate(row):
        if cell == 1:
            p.loadURDF("cube.urdf", [r, c, 0.5], globalScaling=1.0)

# Spawn Robot
start_orientation = p.getQuaternionFromEuler([0, 0, 0])
robot = p.loadURDF("husky/husky.urdf", [START_POS[0], START_POS[1], 0.0], start_orientation)

# Initialize Particle Filter
pf = ParticleFilter(PARTICLE_COUNT, len(WAREHOUSE_MAP), len(WAREHOUSE_MAP[0]))

# Get Path
path = astar(WAREHOUSE_MAP, START_POS, GOAL_POS)
if not path:
    print("CRITICAL ERROR: No path found!")
    exit()
print(f"Path Plan: {path}")

# Debug Visualization (Optional: Draws the path line)
for i in range(len(path)-1):
    p.addUserDebugLine([path[i][0], path[i][1], 0.1], [path[i+1][0], path[i+1][1], 0.1], [0,1,0], 3)

# --- 4. CONTROL LOOP ---
current_target_idx = 0
dt = 1./240.
target_speed = 0 # Track commanded speed
target_turn = 0  # Track commanded turn

while True:
    p.stepSimulation()
    time.sleep(dt)

    # --- SENSORS & LOCALIZATION ---
    # 1. Get Ground Truth (ONLY for the 'Fake Sensor' update)
    gt_pos, gt_orn = p.getBasePositionAndOrientation(robot)
    
    # 2. Update Particle Filter (The "Brain")
    # Predict where we moved based on our last command
    pf.predict(target_speed, target_turn, dt)
    # Correct using our "Fake GPS" (Simulating a sensor)
    pf.update_with_fake_sensor(gt_pos)
    
    # 3. Get ESTIMATED position to drive with
    est_x, est_y, est_theta = pf.get_estimated_pose()
    
    # --- NAVIGATION LOGIC ---
    if current_target_idx < len(path):
        target_x, target_y = path[current_target_idx]
        
        # Calculate distance using ESTIMATED pose (Not Ground Truth!)
        dx = target_x - est_x
        dy = target_y - est_y
        dist = math.sqrt(dx**2 + dy**2)
        target_angle = math.atan2(dy, dx)
        
        # Angle difference (steering error)
        angle_diff = (target_angle - est_theta + math.pi) % (2 * math.pi) - math.pi
        
        # Controller
        if dist < 0.4:
            print(f"Reached {path[current_target_idx]} (Est)")
            current_target_idx += 1
        elif abs(angle_diff) > 0.3:
            # Turn in place
            target_speed = 0
            target_turn = 1.5 * (1 if angle_diff > 0 else -1)
        else:
            # Drive forward
            target_speed = 2.0
            target_turn = 2.0 * angle_diff # Simple P-controller for steering while driving
            
        # Send commands to motors
        left = target_speed - target_turn
        right = target_speed + target_turn
        p.setJointMotorControl2(robot, 2, p.VELOCITY_CONTROL, targetVelocity=left)
        p.setJointMotorControl2(robot, 4, p.VELOCITY_CONTROL, targetVelocity=left)
        p.setJointMotorControl2(robot, 3, p.VELOCITY_CONTROL, targetVelocity=right)
        p.setJointMotorControl2(robot, 5, p.VELOCITY_CONTROL, targetVelocity=right)
        
    else:
        print("MISSION COMPLETE")
        # Stop robot
        for j in [2,3,4,5]: p.setJointMotorControl2(robot, j, p.VELOCITY_CONTROL, targetVelocity=0)
        break