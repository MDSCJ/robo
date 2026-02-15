import pybullet as p
import pybullet_data
import time
import math
import heapq

# --- CONFIGURATION ---
# 0 = Floor, 1 = Wall
WAREHOUSE_MAP = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 1, 1, 1, 1, 0, 1],
    [1, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 1, 0, 1, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1]
]
START_POS = (1, 1)  # (Row, Col) -> Corresponds to x=1, y=1
GOAL_POS = (5, 5)   # Target (Row, Col)

# --- 1. THE A* PLANNER (Person B's Job) ---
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
            return data[::-1] # Return reversed path

        close_set.add(current)
        for i, j in neighbors:
            neighbor = (current[0] + i, current[1] + j)
            if 0 <= neighbor[0] < len(array) and 0 <= neighbor[1] < len(array[0]):
                if array[neighbor[0]][neighbor[1]] == 1: # Wall check
                    continue
            else:
                continue # Out of bounds
                
            tentative_g_score = gscore[current] + 1
            if neighbor in close_set and tentative_g_score >= gscore.get(neighbor, 0):
                continue
                
            if tentative_g_score < gscore.get(neighbor, 0) or neighbor not in [i[1]for i in oheap]:
                came_from[neighbor] = current
                gscore[neighbor] = tentative_g_score
                fscore[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                heapq.heappush(oheap, (fscore[neighbor], neighbor))
    return False

# --- 2. SETUP SIMULATION (Person A's Job) ---
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)
p.loadURDF("plane.urdf")

# Spawn Walls based on Map
for row_idx, row in enumerate(WAREHOUSE_MAP):
    for col_idx, cell in enumerate(row):
        if cell == 1:
            # Load a cube at (row, col)
            p.loadURDF("cube.urdf", [row_idx, col_idx, 0.5], globalScaling=1.0)

# Spawn Robot at Start
robot = p.loadURDF("husky/husky.urdf", [START_POS[0], START_POS[1], 0.0], p.getQuaternionFromEuler([0,0,0]))

# --- 3. EXECUTION LOOP ---
path = astar(WAREHOUSE_MAP, START_POS, GOAL_POS)
print(f"Path Found: {path}")

current_target_idx = 0

def drive_robot(v, w):
    # Simplified motor control for Husky
    left = v - w
    right = v + w
    for joint in [2, 4]: p.setJointMotorControl2(robot, joint, p.VELOCITY_CONTROL, targetVelocity=left)
    for joint in [3, 5]: p.setJointMotorControl2(robot, joint, p.VELOCITY_CONTROL, targetVelocity=right)

while True:
    p.stepSimulation()
    time.sleep(1./240.)
    
    # Get Robot Pose
    pos, orn = p.getBasePositionAndOrientation(robot)
    x, y = pos[0], pos[1]
    yaw = p.getEulerFromQuaternion(orn)[2]
    
    # Check if we have a target
    if current_target_idx < len(path):
        target_x, target_y = path[current_target_idx]
        
        # Distance to target
        dx = target_x - x
        dy = target_y - y
        dist = math.sqrt(dx**2 + dy**2)
        
        # Angle to target
        target_angle = math.atan2(dy, dx)
        angle_diff = (target_angle - yaw + math.pi) % (2 * math.pi) - math.pi
        
        # CONTROL LOGIC (The "Tank" Move)
        if dist < 0.2:
            print(f"Reached waypoint {path[current_target_idx]}")
            current_target_idx += 1 # Next point
        elif abs(angle_diff) > 0.2:
            drive_robot(0, 1.0 * (1 if angle_diff > 0 else -1)) # Turn in place
        else:
            drive_robot(2.0, 0) # Drive straight
            
    else:
        print("GOAL REACHED!")
        drive_robot(0, 0)
        break