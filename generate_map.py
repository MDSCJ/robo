import random

ROWS = 10
COLS = 20
OUTPUT_FILE = "maze_realistic.txt"

# Job locations (row, col) - 0-indexed in list/code but 1-indexed in JOBS_LIST usually?
# Let's check phase5.py: JOBS_LIST = [(1, 1), (1, 18), (8, 1), (5, 10)]
# Also HUMAN_POS = (1, 10)
# Phase5 uses direct indices.
SAFE_SPOTS = {
    (1, 1), (1, 18), 
    (8, 1), (5, 10),
    (1, 10) # Human pos
}

def generate_map():
    # 1. Initialize with zeros
    grid = [[0 for _ in range(COLS)] for _ in range(ROWS)]
    
    # 2. Add Borders
    for r in range(ROWS):
        grid[r][0] = 1
        grid[r][COLS-1] = 1
    for c in range(COLS):
        grid[0][c] = 1
        grid[ROWS-1][c] = 1
        
    # 3. Add Random Obstacles (Interior)
    # Density ~15%
    for r in range(1, ROWS-1):
        for c in range(1, COLS-1):
            if (r, c) in SAFE_SPOTS:
                continue
            
            # Avoid blocking start neighbors too much
            if (r, c) in [(1,2), (2,1)]: 
                continue

            if random.random() < 0.15:
                grid[r][c] = 1
                
    # 4. Write to file
    with open(OUTPUT_FILE, 'w') as f:
        for row in grid:
            line = "".join(str(x) for x in row)
            f.write(line + "\n")
            
    print(f"Map generated: {OUTPUT_FILE}")

if __name__ == "__main__":
    generate_map()
