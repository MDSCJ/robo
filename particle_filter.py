import numpy as np
import math
from typing import List

class ParticleFilter:
    def __init__(self, num_particles: int, map_grid: List[List[int]], cell_size: float = 1.0, start_pose: tuple = None):
        self.num_particles = num_particles
        self.map_grid = np.array(map_grid)
        self.rows, self.cols = self.map_grid.shape
        self.cell_size = cell_size
        
        self.weights = np.ones(num_particles) / num_particles
        self.particles = self._init_particles(start_pose)

    def _init_particles(self, start_pose: tuple = None) -> np.ndarray:
        if start_pose is not None:
            # Initialize around start pose with small noise
            sx, sy, stheta = start_pose
            particles = np.zeros((self.num_particles, 3))
            
            particles[:, 0] = sx + np.random.normal(0, 0.2, self.num_particles)
            particles[:, 1] = sy + np.random.normal(0, 0.2, self.num_particles)
            particles[:, 2] = stheta + np.random.normal(0, 0.1, self.num_particles)
            
            # Ensure theta is within [-pi, pi]
            particles[:, 2] = (particles[:, 2] + math.pi) % (2 * math.pi) - math.pi
            
            return particles
        
        # Global initialization (Kidnapped Robot)
        free_cells = []
        for r in range(self.rows):
            for c in range(self.cols):
                if self.map_grid[r, c] == 0:
                    # Center of the cell
                    center_x = r * self.cell_size + self.cell_size / 2.0
                    center_y = c * self.cell_size + self.cell_size / 2.0
                    free_cells.append((center_x, center_y))
        
        if len(free_cells) == 0:
            raise ValueError("No free cells in map! Check your map_realistic.txt file.")
        
        particles = np.zeros((self.num_particles, 3))
        chosen = np.random.choice(len(free_cells), self.num_particles)
        
        for i, idx in enumerate(chosen):
            cx, cy = free_cells[idx]
            particles[i, 0] = cx + np.random.uniform(-0.2, 0.2)
            particles[i, 1] = cy + np.random.uniform(-0.2, 0.2)
            particles[i, 2] = np.random.uniform(-math.pi, math.pi)
        
        return particles

    def predict(self, v: float, w: float, dt: float):
        """Move particles based on control input (odometry)."""
        # Add noise to simulate real-world uncertainty
        v_noisy = v + np.random.normal(0, 0.1, self.num_particles) # Reduced noise for stability
        w_noisy = w + np.random.normal(0, 0.05, self.num_particles)
        
        self.particles[:, 2] += w_noisy * dt
        self.particles[:, 2] = (self.particles[:, 2] + math.pi) % (2 * math.pi) - math.pi
        
        self.particles[:, 0] += v_noisy * np.cos(self.particles[:, 2]) * dt
        self.particles[:, 1] += v_noisy * np.sin(self.particles[:, 2]) * dt

    def update(self, real_scan: np.ndarray, num_rays: int, max_range: float = 10.0, sigma_hit: float = 0.5):
        """Update particle weights based on sensor data."""
        angles = np.linspace(-math.pi, math.pi, num_rays, endpoint=False)
        expected = np.zeros((self.num_particles, num_rays))
        
        for i in range(self.num_particles):
            px, py, ptheta = self.particles[i]
            for j, rel_angle in enumerate(angles):
                angle = ptheta + rel_angle
                expected[i, j] = self._ray_cast(px, py, angle, max_range)
        
        # Calculate Gaussian likelihood
        sq_diff = (real_scan - expected) ** 2
        likelihoods = np.exp(np.sum(-sq_diff / (2 * sigma_hit**2), axis=1))
        
        # Avoid zero weights
        likelihoods = np.clip(likelihoods, 1e-12, None)
        
        self.weights *= likelihoods
        self.weights /= np.sum(self.weights) if np.sum(self.weights) > 0 else 1

    def _ray_cast(self, x: float, y: float, angle: float, max_range: float) -> float:
        """Raycasting to find expected distance to wall for a particle."""
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        
        # Avoid division by zero
        if abs(cos_a) < 1e-6: cos_a = 1e-6 if cos_a >= 0 else -1e-6
        if abs(sin_a) < 1e-6: sin_a = 1e-6 if sin_a >= 0 else -1e-6
        
        map_x = math.floor(x / self.cell_size)
        map_y = math.floor(y / self.cell_size)
        
        delta_x = abs(self.cell_size / cos_a)
        delta_y = abs(self.cell_size / sin_a)
        
        step_x = 1 if cos_a > 0 else -1
        step_y = 1 if sin_a > 0 else -1
        
        # Initial distance to side of cell
        if step_x > 0:
            dist_x = (map_x + 1) * self.cell_size - x
        else:
            dist_x = x - map_x * self.cell_size
        dist_x /= abs(cos_a)

        if step_y > 0:
            dist_y = (map_y + 1) * self.cell_size - y
        else:
            dist_y = y - map_y * self.cell_size
        dist_y /= abs(sin_a)
        
        dist = 0.0
        while dist < max_range:
            if dist_x < dist_y:
                dist = dist_x
                dist_x += delta_x
                map_x += step_x
            else:
                dist = dist_y
                dist_y += delta_y
                map_y += step_y
            
            if not (0 <= map_x < self.rows and 0 <= map_y < self.cols):
                return max_range
            
            if self.map_grid[map_x, map_y] == 1:
                return dist
        
        return max_range

    def resample(self):
        """Low-variance resampling."""
        neff = 1.0 / np.sum(self.weights ** 2)
        if neff < self.num_particles / 2.0:
            cumsum = np.cumsum(self.weights)
            r = np.random.uniform(0, 1.0 / self.num_particles)
            # Efficient resampling using numpy
            indices = np.searchsorted(cumsum, r + np.arange(self.num_particles) / self.num_particles)
            self.particles = self.particles[indices]
            self.weights = np.ones(self.num_particles) / self.num_particles

    def get_estimated_pose(self) -> tuple:
        """Returns the mean pose (x, y, theta)."""
        x = np.mean(self.particles[:, 0])
        y = np.mean(self.particles[:, 1])
        # Average angles correctly using atan2
        theta = math.atan2(np.mean(np.sin(self.particles[:, 2])), np.mean(np.cos(self.particles[:, 2])))
        return x, y, theta