import pybullet as p
import pybullet_data
import time
import math
import numpy as np
from typing import List, Tuple, Dict

class SimulationLayer:
    """
    Handles the PyBullet simulation, map loading, and robot control.
    """
    def __init__(self, map_file: str, gui_mode: bool = False, time_step: float = 1/240.0):
        self.map_file = map_file
        self.gui_mode = gui_mode
        self.time_step = time_step
        self.robot_id = None
        self.physics_client = None
        
        self.cell_size = 1.0 # meters per cell
        self.grid = []
        self.rows = 0
        self.cols = 0
        
        self.setup_world()

    def setup_world(self):
        """Initializes PyBullet and loads the map."""
        if self.gui_mode:
            self.physics_client = p.connect(p.GUI)
        else:
            self.physics_client = p.connect(p.DIRECT)
            
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        p.setTimeStep(self.time_step)
        
        # Load Plane
        p.loadURDF("plane.urdf")
        
        # Load Map
        self._load_map_from_file()
        self._build_maze()
        
        # Spawn Robot (Find a free spot)
        start_pos = self._find_start_pos()
        self._spawn_robot(start_pos)

    def _load_map_from_file(self):
        """Reads the grid map."""
        with open(self.map_file, 'r') as f:
            self.grid = [[int(char) for char in line.strip()] for line in f if line.strip()]
        self.rows = len(self.grid)
        self.cols = len(self.grid[0]) if self.rows > 0 else 0

    def _build_maze(self):
        """Creates physical walls from the grid."""
        # Lower walls: Height = 0.4m (halfExtent = 0.2)
        half_extents = [self.cell_size/2, self.cell_size/2, 0.2]
        col_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
        vis_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=[0.5, 0.5, 0.5, 1])
        
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r][c] == 1: # Wall
                    p.createMultiBody(baseMass=0,
                                      baseCollisionShapeIndex=col_shape,
                                      baseVisualShapeIndex=vis_shape,
                                      basePosition=[r * self.cell_size + 0.5, c * self.cell_size + 0.5, 0.2])

    def _find_start_pos(self) -> List[float]:
        """Finds a free cell for the robot."""
        for r in range(1, self.rows):
            for c in range(1, self.cols):
                if self.grid[r][c] == 0:
                    return [r * self.cell_size + 0.5, c * self.cell_size + 0.5, 0.1]
        return [0, 0, 0.1]

    def _spawn_robot(self, pos: List[float]):
        """Loads the Husky robot."""
        # SIZE FIX: globalScaling=0.5
        self.robot_id = p.loadURDF("husky/husky.urdf", pos, p.getQuaternionFromEuler([0, 0, 0]), globalScaling=0.5)

    def move_robot(self, v: float, w: float):
        """
        Controls robot velocity.
        """
        # Husky is 4-wheel skid steer. Scaled by 0.5.
        width = 0.5 * 0.5 
        
        left_vel = v - w * width
        right_vel = v + w * width
        
        p.setJointMotorControl2(self.robot_id, 2, p.VELOCITY_CONTROL, targetVelocity=left_vel)
        p.setJointMotorControl2(self.robot_id, 4, p.VELOCITY_CONTROL, targetVelocity=left_vel)
        p.setJointMotorControl2(self.robot_id, 3, p.VELOCITY_CONTROL, targetVelocity=right_vel)
        p.setJointMotorControl2(self.robot_id, 5, p.VELOCITY_CONTROL, targetVelocity=right_vel)

    def get_ground_truth_pose(self) -> Tuple[float, float, float]:
        """Returns (x, y, theta)."""
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        return pos[0], pos[1], yaw

    def get_odometry(self) -> Tuple[float, float]:
        """Returns the actual Linear (v) and Angular (w) velocity of the robot."""
        if self.robot_id is None: return 0.0, 0.0
        
        lin_vel, ang_vel = p.getBaseVelocity(self.robot_id)
        # lin_vel is (vx, vy, vz) in world frame.
        # ang_vel is (wx, wy, wz) in world frame.

        _, _, yaw = self.get_ground_truth_pose()
        
        # Project world velocity onto robot forward vector
        v = lin_vel[0] * math.cos(yaw) + lin_vel[1] * math.sin(yaw)
        w = ang_vel[2]
        
        return v, w

    def step(self):
        """Advances simulation by one step."""
        p.stepSimulation()
        # SPEED HACK: Sleep is removed so it runs as fast as possible
        if self.gui_mode:
            pass 

    def get_scan(self, num_rays: int, max_range: float = 10.0) -> np.ndarray:
        """
        Simulates 2D Lidar.
        """
        x, y, yaw = self.get_ground_truth_pose()
        
        angles = np.linspace(-math.pi, math.pi, num_rays, endpoint=False)
        rays_from = []
        rays_to = []
        
        start_pos = [x, y, 0.3] # Lidar height
        
        for angle in angles:
            global_angle = yaw + angle
            end_x = x + max_range * math.cos(global_angle)
            end_y = y + max_range * math.sin(global_angle)
            end_pos = [end_x, end_y, 0.3]
            
            rays_from.append(start_pos)
            rays_to.append(end_pos)
            
        results = p.rayTestBatch(rays_from, rays_to)
        distances = []
        
        for hit in results:
            hit_fraction = hit[2]
            dist = hit_fraction * max_range
            distances.append(dist)
            
        return np.array(distances)

    def close(self):
        p.disconnect()