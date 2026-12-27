import random
import math
import time

import pygame

import json
import os
import pygame.display
import numpy as np

import sys

import argparse
import antz_paths

# Pi-specific imports
try:
    from sugarpie import pisugar
    PISUGAR_AVAILABLE = True
except ImportError:
    PISUGAR_AVAILABLE = False

try:
    from gpiozero import Button as GPIOButton
    GPIOZERO_AVAILABLE = True
except ImportError:
    GPIOZERO_AVAILABLE = False

# Brain size limits (global constants)
MIN_BRAIN_SIZE = 24
MAX_BRAIN_SIZE = 128

# Pheromone limits
MAX_PHEROMONE = 10  # Hard cap on a cell's pheromone value
# Deposit strength right at the source (nest / food pickup). A cell holds the
# STRONGEST deposit made on it (max rule, see AntColony.update), so the field
# encodes distance-to-source, not traffic. Sensors are normalised by this.
PHEROMONE_PEAK = 3.0

# Total turning allowed per sim step (radians). Synapse outputs into turn()
# are summed over the brain pass and applied once, clamped to this.
MAX_TURN_PER_STEP = 1.0

# A synapse's effective weight is its force value, limited to this range.
# (It used to be tanh(force), which capped every synapse below 1 and made
# brains stack several copies of one synapse to get a strong response.)
MAX_SYNAPSE_WEIGHT = 4.0


def synapse_weight(frc):
    if frc > MAX_SYNAPSE_WEIGHT:
        return MAX_SYNAPSE_WEIGHT
    if frc < -MAX_SYNAPSE_WEIGHT:
        return -MAX_SYNAPSE_WEIGHT
    return float(frc)

# Tools (evaluate.py) set this False before building a colony so benchmark
# runs do not write multi-MB death logs.
DEATH_LOG_ENABLED = True

# Leaderboard size
MAX_LEADERBOARD_SIZE = 200  # Number of best ants to keep

# Report generation settings
REPORT_INTERVAL = 10000  # Generate diagnostic report every N steps

# Precomputed constant for the hot turn()/direction math
TWO_PI = math.pi * 2


def BrainToColor(brain):
    """Convert a brain to a color using the force values of the first 3 synapses"""
    if len(brain) < 3:
        return [128, 128, 128]
    
    # Use the first 3 synapse force values directly for R, G, B
    RV = abs(brain[0][3]) * 255
    GV = abs(brain[1][3]) * 255
    BV = abs(brain[2][3]) * 255
    
    # Limit RGB values to 0-255
    RV = min(max(int(RV), 0), 255)
    GV = min(max(int(GV), 0), 255)
    BV = min(max(int(BV), 0), 255)
    
    return [RV, GV, BV]

class Ant:
    # Pre-computed trig values for 4 cardinal directions (front, left, right, back)
    # Keys are angle offsets, values are (cos, sin) tuples
    _TRIG_CACHE = {
        0.0: (1.0, 0.0),                    # Front
        -math.pi/2: (0.0, -1.0),            # Left
        math.pi/2: (0.0, 1.0),              # Right  
        math.pi: (-1.0, 0.0),               # Back
    }
    
    def __init__(self, colony):
        self.colony = colony  # Add this line to store a reference to the colony

        self.brain = []
        self.antID = [] # a unique id for the ant, if it is a mutation, new ant, clone or child. Clones also get a count

        self.neurons = [ 0 for i in range(6) ]
        self.fitness = 0
        self.fitness_sources = {}  # per-source breakdown for post-hoc analysis
        self.birthStep = colony.totalSteps
        self.life_events = []  # list of [step, kind, dist] entries: kind in {"pickup", "deliver"},
                               # dist = food's distance from nest in tiles (older logs lack it)
        self.direction = 0
        self.pDirection = 0
        self.x = 0
        self.y = 0
        # self.energy = 100
        self.life = colony.baseLife
        self.FoodConsumed = 0
        self.blockedFront = False
        self.ClossestFood = [-1,-1]

        self.carryingFood = False
        
        # Navigation fitness tracking
        self.foodPickupPos = None  # Store position where food was picked up
        self.navigationFitness = 0  # Store calculated navigation fitness
        
        self.FarthestTraveled = 0 # the farthest the ant has traveled from the hive give a fitness bonus when dead
        self.epochFoodBase = 0   # FoodConsumed snapshot at the last world reset (epoch curriculum)
        
        # Track previous cell position to only drop pheromones when moving to new cell
        self.prevCellX = -1
        self.prevCellY = -1

        # Simple recurrence - track last outputs
        self.lastMoveAmount = 0.0  # Last move output (normalized)
        self.lastTurnAmount = 0.0  # Last turn output (normalized)

        #self.InputSources = [ self.getDirection,self.getPdirection, self.getBlockedFront, self.foodDir, self.foodFront, self.oscillate, self.randomNum, self.GetPherFront, self.closeToFood ]
        self.InputSources = [
            self.getDirection, self.getPdirection, self.getBlockedFront,
            self.foodDir, self.foodFront, self.oscillate, self.randomNum,
            self.getNestPherFront, self.getFoodPherFront, self.closeToFood,
            self.getNestPherLeft, self.getNestPherRight, self.getNestPherBack,
            self.getFoodPherLeft, self.getFoodPherRight, self.getFoodPherBack,
            self.getHiveDirection, self.getHiveDistance,
            self.isCarryingFood,
            # Terrain density sensors (sense how hard terrain is in each direction)
            self.getTerrainFront, self.getTerrainLeft, 
            self.getTerrainRight, self.getTerrainBack,
            # Recurrence inputs (indices 23, 24) - remember last outputs
            self.getLastMove, self.getLastTurn,
            # 25: constant 1 - lets a brain express "walk forward by default"
            self.getBias,
            # 26, 27: goal-scent compass. Reads FOOD pheromone while searching
            # and NEST pheromone while carrying (the brain is additive and
            # cannot do that switch itself - same reason foodDir/hiveDir are
            # state-gated).
            self.getTrailDir, self.getTrailStrength
        ]

       
        self.OutputDestinations = [ self.move, self.turn ]

        # # Dual pheromone tracking
        # self.nestPherFront = 0
        # self.foodPherFront = 0
        
        self.posHistory = []

        # --- Path recording (pen-plotter SVG/PDF export) ---
        self.recorded = False   # flagged for the active recording session
        self.recordPath = []    # full, uncapped birth-to-death path (world coords)

        self.DebugBrain = False
        
        self.Color = []
        self.family = None  # set when the colony evolves by families (families.py)
        
        # Cached sensor values - computed once per frame for performance
        self._cached_nest_pher_front = 0
        self._cached_nest_pher_left = 0
        self._cached_nest_pher_right = 0
        self._cached_nest_pher_back = 0
        self._cached_food_pher_front = 0
        self._cached_food_pher_left = 0
        self._cached_food_pher_right = 0
        self._cached_food_pher_back = 0
        self._cached_hive_direction = 0
        self._cached_hive_distance = 0
        self._cached_trail_dir = 0.0
        self._cached_trail_strength = 0.0
        self._turn_acc = 0.0  # summed turn output for this brain pass
        # Cached terrain density sensors (normalized 0-1)
        self._cached_terrain_front = 0
        self._cached_terrain_left = 0
        self._cached_terrain_right = 0
        self._cached_terrain_back = 0
        self._sensors_computed = False  # Flag to track if sensors need recomputing

    def add_fitness(self, amount, source):
        """Add to fitness AND record the source for post-hoc reward decomposition.
        Fitness is hard-floored at 0; if a negative amount would push it below,
        only the portion actually applied is recorded in the source breakdown
        (so the sum of sources always equals self.fitness)."""
        new_fitness = self.fitness + amount
        if new_fitness < 0:
            # Only the portion that brought us to 0 is "real"
            applied = -self.fitness
            self.fitness = 0
        else:
            applied = amount
            self.fitness = new_fitness
        if source in self.fitness_sources:
            self.fitness_sources[source] += applied
        else:
            self.fitness_sources[source] = applied
        


    def create_brain(self, size=None):
        """Create_Brain : create a random brain"""
        if size is None:
            size = MAX_BRAIN_SIZE
        brainSize = random.randint(MIN_BRAIN_SIZE, size)
        for i in range(brainSize):
            src = random.random() > 0.5
            dest = random.random() > 0.5
            if src:
                selectorSrc = random.randint(0, len(self.InputSources) - 1)
            else:
                selectorSrc = random.randint(0, len(self.neurons) - 1)
            if dest:
                selectorDst = random.randint(0, len(self.OutputDestinations) - 1)
            else:
                selectorDst = random.randint(0, len(self.neurons) - 1)
            frc = random.uniform(-1, 1)
            tanh_frc = synapse_weight(frc)  # cached effective weight
            self.brain.append((src, selectorSrc, selectorDst, frc, dest, tanh_frc))
        self.SetColor()
           
    def SetColor(self):
        """SetColor() : set the color of the ant"""
        COLOR = BrainToColor(self.brain)

        self.Color = COLOR
    
    def precompute_sensors(self):
        """Precompute all sensor values once per frame for performance.
        This avoids redundant grid lookups and trig calculations during RunBrain()."""
        
        # Cache direction trig values once
        cos_dir = math.cos(self.direction)
        sin_dir = math.sin(self.direction)
        
        # Direction vectors: left = rotate -90 deg, right = +90 deg, back = 180
        dx_left, dy_left = sin_dir, -cos_dir
        dx_right, dy_right = -sin_dir, cos_dir
        dx_back, dy_back = -cos_dir, -sin_dir

        if self.colony.pheromoneBlind:
            # Ablation switch (evaluate.py): the ant smells nothing. Used to
            # measure how much a colony actually relies on pheromones.
            self._cached_nest_pher_front = self._cached_nest_pher_left = 0.0
            self._cached_nest_pher_right = self._cached_nest_pher_back = 0.0
            self._cached_food_pher_front = self._cached_food_pher_left = 0.0
            self._cached_food_pher_right = self._cached_food_pher_back = 0.0
            self._cached_trail_dir = 0.0
            self._cached_trail_strength = 0.0
        else:
            # 8 pheromone sensors, each the mean of a short line of cells,
            # normalised to 0-1 by the peak deposit strength.
            sense = self._sense_line_fast
            ngrid = self.colony.nestPheromoneGrid
            fgrid = self.colony.foodPheromoneGrid
            inv = 1.0 / PHEROMONE_PEAK
            self._cached_nest_pher_front = sense(ngrid, cos_dir, sin_dir, steps=3) * inv
            self._cached_food_pher_front = sense(fgrid, cos_dir, sin_dir, steps=3) * inv
            self._cached_nest_pher_left = sense(ngrid, dx_left, dy_left, steps=3) * inv
            self._cached_food_pher_left = sense(fgrid, dx_left, dy_left, steps=3) * inv
            self._cached_nest_pher_right = sense(ngrid, dx_right, dy_right, steps=3) * inv
            self._cached_food_pher_right = sense(fgrid, dx_right, dy_right, steps=3) * inv
            self._cached_nest_pher_back = sense(ngrid, dx_back, dy_back, steps=3) * inv
            self._cached_food_pher_back = sense(fgrid, dx_back, dy_back, steps=3) * inv
            # Partial ablations (evaluate.py): smell only one of the two scents.
            if self.colony.blindNestScent:
                self._cached_nest_pher_front = self._cached_nest_pher_left = 0.0
                self._cached_nest_pher_right = self._cached_nest_pher_back = 0.0
            if self.colony.blindFoodScent:
                self._cached_food_pher_front = self._cached_food_pher_left = 0.0
                self._cached_food_pher_right = self._cached_food_pher_back = 0.0

            # Goal-scent compass: which way is the scent this ant currently
            # wants (food scent when searching, nest scent when carrying)
            # strongest? Same format as foodDir/hiveDir: relative angle / pi,
            # positive = to the right, 0 = dead ahead or no scent at all.
            # Because the field falls off with distance from its source,
            # "strongest" means "toward the source", so one synapse from this
            # input to turn() is trail-following.
            if self.carryingFood:
                gf, gl = self._cached_nest_pher_front, self._cached_nest_pher_left
                gr, gb = self._cached_nest_pher_right, self._cached_nest_pher_back
            else:
                gf, gl = self._cached_food_pher_front, self._cached_food_pher_left
                gr, gb = self._cached_food_pher_right, self._cached_food_pher_back
            strongest = gf
            if gl > strongest:
                strongest = gl
            if gr > strongest:
                strongest = gr
            if gb > strongest:
                strongest = gb
            if strongest > 0.0:
                self._cached_trail_dir = math.atan2(gr - gl, gf - gb) / math.pi
                self._cached_trail_strength = strongest if strongest < 1.0 else 1.0
            else:
                self._cached_trail_dir = 0.0
                self._cached_trail_strength = 0.0

        # Cache hive direction and distance (also computed multiple times)
        dx_hive = self.colony.hivePos[0] - self.x
        dy_hive = self.colony.hivePos[1] - self.y
        
        # Hive direction
        angle_to_hive = math.atan2(dy_hive, dx_hive)
        relative_angle = angle_to_hive - self.direction
        # Normalize to [-pi, pi] using modulo (faster than while loops)
        relative_angle = (relative_angle + math.pi) % (2 * math.pi) - math.pi
        self._cached_hive_direction = relative_angle / math.pi
        
        # Hive distance (use pre-cached max_diagonal for performance)
        distance = math.hypot(dx_hive, dy_hive)
        self._cached_hive_distance = 1 - (distance / self.colony.max_diagonal)
        
        # Precompute terrain density sensors (normalized 0-1, where 1 = max density)
        # Front
        self._cached_terrain_front = self._sense_terrain_fast(cos_dir, sin_dir)
        # Left
        self._cached_terrain_left = self._sense_terrain_fast(dx_left, dy_left)
        # Right
        self._cached_terrain_right = self._sense_terrain_fast(dx_right, dy_right)
        # Back
        self._cached_terrain_back = self._sense_terrain_fast(dx_back, dy_back)
        
        self._sensors_computed = True
    
    def _sense_terrain_fast(self, dx, dy, steps=2):
        """Sense terrain density in a direction, returns normalized value 0-1
        Walls (WALL_DENSITY = -1) are treated as maximum density (impassable)"""
        total_density = 0.0
        x, y = self.x, self.y
        max_density = self.colony.maxTerrainDensity
        for i in range(1, steps + 1):
            ax = int(x + dx * i)
            ay = int(y + dy * i)
            val = self.colony.terrainGrid.GetVal(ax, ay)
            if val not in (0, False, None):
                # Treat walls as maximum density so ants sense them as impassable
                if val == self.colony.WALL_DENSITY:
                    total_density += max_density
                else:
                    total_density += val
        # Normalize: max possible is steps * maxTerrainDensity
        # Return average density normalized to 0-1
        return (total_density / steps) / max_density
    
    def _sense_line_fast(self, grid, dx, dy, steps=3, step=1.0):
        """Fast sensor line sensing with pre-computed direction vectors"""
        acc = 0.0
        x, y = self.x, self.y
        for i in range(1, steps + 1):
            ax = int(x + dx * (i * step))
            ay = int(y + dy * (i * step))
            v = grid.GetVal(ax, ay)
            if v not in (0, False, None):
                acc += v
        return acc / steps
           
    def calculateNavigationFitness(self, currentPos=None):
        """
        Calculate fitness based on actual PROGRESS toward hive.
        Returns positive value for progress toward hive, negative for moving away.
        This rewards efficient navigation, not circuitous paths.
        """
        if self.foodPickupPos is None:
            return 0
        
        if currentPos is None:
            currentPos = [self.x, self.y]
        
        # Distance from where food was picked up to the hive
        pickup_to_hive = math.hypot(self.foodPickupPos[0] - self.colony.hivePos[0],
                                    self.foodPickupPos[1] - self.colony.hivePos[1])
        
        # Distance from current position to the hive
        current_to_hive = math.hypot(currentPos[0] - self.colony.hivePos[0],
                                     currentPos[1] - self.colony.hivePos[1])
        
        # Progress = how much CLOSER to hive the ant got (positive = moved toward hive)
        progress = pickup_to_hive - current_to_hive
        
        # 5 points per tile of actual progress toward hive
        # Cap penalty to prevent catastrophic fitness loss for wandering
        if progress >= 0:
            return int(progress * 5)
        else:
            return max(-100, int(progress * 5))  # Cap penalty at -100
    
    def closeToFood(self):
        """closeToFood() : returns true if the ant is close to food"""
        #if closest food is found, return true
        
        isClose = 0
        
        if self.ClossestFood != [-1,-1]:
            isClose = 1
        else:
            isClose = 0
        if self.DebugBrain:
            print(f'isClose: {isClose}')
        return isClose

    def RunBrain(self):
        """One brain step (simultaneous update).

        Every synapse reads the same snapshot - this step's sensor values and
        the neuron values left by the previous step - and all effects are
        summed before anything changes. So the order of synapses in the list
        no longer matters, an input is sampled once per step, and the ant
        makes exactly one move and one turn per step. This is the rule the
        GPU trainer (gpu_sim.py) implements, so a brain behaves the same in
        both."""
        if self.DebugBrain:
            self._RunBrainDebug()
            return

        neurons = self.neurons
        srcs = self.InputSources
        n_in = len(srcs)
        n_neu = len(neurons)
        tanh = math.tanh
        ivals = [None] * n_in
        nvals = [tanh(v) for v in neurons]
        nacc = [0.0] * n_neu
        move_acc = 0.0
        turn_acc = 0.0

        for syn in self.brain:
            if syn[0]:
                i = syn[1] % n_in
                val = ivals[i]
                if val is None:
                    val = ivals[i] = srcs[i]()
            else:
                val = nvals[syn[1] % n_neu]
            out = val * syn[5]
            if syn[4]:
                if syn[2] & 1:
                    turn_acc += out
                else:
                    move_acc += out
            else:
                nacc[syn[2] % n_neu] += out

        for i in range(n_neu):
            v = neurons[i] + nacc[i]
            if v > 10.0:
                v = 10.0
            elif v < -10.0:
                v = -10.0
            neurons[i] = v * 0.9   # decay so activity fades without input

        self.move(move_acc)
        self._turn_acc = turn_acc
        self._apply_turn()

    def _apply_turn(self):
        """Apply this step's summed turn output once, clamped."""
        t = self._turn_acc
        if t > MAX_TURN_PER_STEP:
            t = MAX_TURN_PER_STEP
        elif t < -MAX_TURN_PER_STEP:
            t = -MAX_TURN_PER_STEP
        self.lastTurnAmount = t
        if t != 0.0:
            self.direction = (self.direction + t) % TWO_PI

    def _RunBrainDebug(self):
        """Same rule as RunBrain, printing every synapse (brain debug mode)."""
        neurons = self.neurons
        srcs = self.InputSources
        n_in = len(srcs)
        n_neu = len(neurons)
        ivals = [None] * n_in
        nvals = [math.tanh(v) for v in neurons]
        nacc = [0.0] * n_neu
        outs = [0.0, 0.0]
        for n, syn in enumerate(self.brain):
            if syn[0]:
                i = syn[1] % n_in
                if ivals[i] is None:
                    ivals[i] = srcs[i]()
                val = ivals[i]
                src_name = srcs[i].__name__
            else:
                i = syn[1] % n_neu
                val = nvals[i]
                src_name = f'neuron {i}'
            out = val * syn[5]
            if syn[4]:
                outs[syn[2] & 1] += out
                dst_name = 'turn' if syn[2] & 1 else 'move'
            else:
                nacc[syn[2] % n_neu] += out
                dst_name = f'neuron {syn[2] % n_neu}'
            print(f'Synapse {n}: {src_name} = {val:+.3f}  x weight {syn[5]:+.3f}  ->  {dst_name} {out:+.3f}')
        for i in range(n_neu):
            v = max(-10.0, min(10.0, neurons[i] + nacc[i]))
            neurons[i] = v * 0.9
        print(f'move {outs[0]:+.3f}  turn {outs[1]:+.3f}')
        print('-------------------------')
        self.move(outs[0])
        self._turn_acc = outs[1]
        self._apply_turn()


    def randomNum(self):
        """randomNum() : returns a random number between -1 and 1"""
        return random.random() * 2 - 1
    

    def oscillate(self):
        """oscillate() : returns a value between -1 and 1"""
        return math.sin(self.life/10)
    
    # def getDirection(self):
    #     """getDirection() : returns the direction of the ant in -1 to 1 """
    #     outDir = self.direction % (2*math.pi) / (2*math.pi)
    #     return outDir

    # def getPdirection(self):
    #     """getPdirection() : returns the previous direction of the ant in -1 to 1 """
    #     return self.pDirection / (2*math.pi)
    
    def getDirection(self):
        a = (self.direction + math.pi) % (2*math.pi) - math.pi   # [-pi,pi]
        return a / math.pi                                       # [-1,1]

    def getPdirection(self):
        a = (self.pDirection + math.pi) % (2*math.pi) - math.pi
        return a / math.pi

    # def getEnergy(self):
    #     """getEnergy() : returns the energy of the ant """
    #     return self.energy
    
    def getLife(self):
        """getLife() : returns the life of the ant """
        return self.life

    def getBlockedFront(self):
        """getBlockedFront() : returns true if the ant is blocked in front of it """
        # figure out the direction of the ant and the tile in front of it
        # if the tile in front of it is a wall return true
        return 1 if self.blockedFront else 0
     
    def _sense_line(self, grid, steps=3, step=1.0, angle=0.0):
        """Sense pheromone values along a line in a given direction"""
        acc = 0.0
        
        # Use cached trig for cardinal directions, compute once for others
        if angle in Ant._TRIG_CACHE:
            # Rotate cached unit vector by ant's direction
            cached_cos, cached_sin = Ant._TRIG_CACHE[angle]
            dir_cos = math.cos(self.direction)
            dir_sin = math.sin(self.direction)
            # Rotation formula: (x', y') = (x*cos - y*sin, x*sin + y*cos)
            dx = cached_cos * dir_cos - cached_sin * dir_sin
            dy = cached_cos * dir_sin + cached_sin * dir_cos
        else:
            # Fallback for non-cardinal angles
            dx = math.cos(self.direction + angle)
            dy = math.sin(self.direction + angle)
        
        for i in range(1, steps+1):
            ax = int(self.x + dx * (i*step))
            ay = int(self.y + dy * (i*step))
            v = grid.GetVal(ax, ay)
            if v not in (0, False, None):
                acc += v
        return acc / steps

    # Nest pheromone sensors (dropped by ants NOT carrying food - paths to nest)
    # These now return cached values computed by precompute_sensors()
    def getNestPherFront(self):
        """getNestPherFront() : returns the amount of nest pheromone in front of the ant """
        return self._cached_nest_pher_front
    
    def getNestPherLeft(self):
        """getNestPherLeft() : returns the amount of nest pheromone to the left of the ant """
        return self._cached_nest_pher_left

    def getNestPherRight(self):
        """getNestPherRight() : returns the amount of nest pheromone to the right of the ant """
        return self._cached_nest_pher_right

    def getNestPherBack(self):
        """getNestPherBack() : returns the amount of nest pheromone behind the ant """
        return self._cached_nest_pher_back

    # Food pheromone sensors (dropped by ants carrying food - paths to food)
    def getFoodPherFront(self):
        """getFoodPherFront() : returns the amount of food pheromone in front of the ant """
        return self._cached_food_pher_front
    
    def getFoodPherLeft(self):
        """getFoodPherLeft() : returns the amount of food pheromone to the left of the ant """
        return self._cached_food_pher_left

    def getFoodPherRight(self):
        """getFoodPherRight() : returns the amount of food pheromone to the right of the ant """
        return self._cached_food_pher_right

    def getFoodPherBack(self):
        """getFoodPherBack() : returns the amount of food pheromone behind the ant """
        return self._cached_food_pher_back

    
    def getHiveDirection(self):
        """getHiveDirection() : relative direction to hive, only while carrying food (else 0) """
        # Gated by carrying state. The brain is purely additive (no way to
        # multiply two inputs), so an ungated hive direction dragged every
        # brain that wired it toward home even when it should explore
        # outbound. Mirrors foodDir, which is already 0 while carrying.
        # With both gates, "steer toward goal" is expressible in 2 synapses.
        if not self.colony.homeSenseEnabled:
            return 0
        return self._cached_hive_direction if self.carryingFood else 0

    def getHiveDistance(self):
        """getHiveDistance() : returns the normalized inverse distance to the hive """
        if not self.colony.homeSenseEnabled:
            return 0
        return self._cached_hive_distance


    def isCarryingFood(self):
        """isCarryingFood() : returns 1 if the ant is carrying food, else 0 """
        return 1 if self.carryingFood else 0

    # Terrain density sensors - return normalized values (0-1) where 1 = max density
    def getTerrainFront(self):
        """getTerrainFront() : returns terrain density in front (0-1, higher = harder) """
        return self._cached_terrain_front
    
    def getTerrainLeft(self):
        """getTerrainLeft() : returns terrain density to the left (0-1, higher = harder) """
        return self._cached_terrain_left
    
    def getTerrainRight(self):
        """getTerrainRight() : returns terrain density to the right (0-1, higher = harder) """
        return self._cached_terrain_right
    
    def getTerrainBack(self):
        """getTerrainBack() : returns terrain density behind (0-1, higher = harder) """
        return self._cached_terrain_back

    def getLastMove(self):
        """getLastMove() : returns the last move amount (-1 to 1)"""
        return self.lastMoveAmount

    def getLastTurn(self):
        """getLastTurn() : returns the last turn amount (-1 to 1)"""
        return self.lastTurnAmount

    def getBias(self):
        """getBias() : constant 1 """
        return 1.0

    def getTrailDir(self):
        """getTrailDir() : bearing of the strongest goal scent (-1..1, 0 = ahead/none) """
        return self._cached_trail_dir

    def getTrailStrength(self):
        """getTrailStrength() : strength of the goal scent around the ant (0-1) """
        return self._cached_trail_strength

    def foodDir(self):
        """foodDir() : returns the direction of the closest food """
        # return the relative direction of the closest food in a value between -1 and 1
        # if there is no food return 0
        if self.ClossestFood == [-1,-1]:
            return 0
        
        #get the direction of the food
        dx = self.ClossestFood[0] - self.x
        dy = self.ClossestFood[1] - self.y
        
        angle = math.atan2(dy, dx)
        relative_angle = angle - self.direction
        # Normalize to [-pi, pi] to ensure output is [-1, 1]
        relative_angle = (relative_angle + math.pi) % (2 * math.pi) - math.pi
        return relative_angle / math.pi
 
    def foodFront(self):
        """foodFront() : returns the distance to the closest food in front of the ant """
        if self.ClossestFood == [-1,-1]:
            return 0
        dx = self.ClossestFood[0] - self.x
        dy = self.ClossestFood[1] - self.y
        dist = math.sqrt(dx*dx + dy*dy)
        if dist > 5:
            return 0
        # compare radians to radians
        viewAngle = math.radians(20)  # 10 degrees → radians
        angleToFood = abs(math.atan2(dy, dx) - self.direction)
        # normalize to [0, π]
        while angleToFood > math.pi:
            angleToFood -= 2*math.pi
        angleToFood = abs(angleToFood)
        if angleToFood < viewAngle:
            return 1 - dist / 5
        return 0
    
    def move(self, amount):
        """move() : walk `amount` cells (clamped to -1..1) in the facing
        direction. Called once per step with the summed move output.
        Movement is walked in substeps so a diagonal step can't slip between
        perpendicular walls."""
        if amount > 1.0:
            amount = 1.0
        elif amount < -1.0:
            amount = -1.0
        self.lastMoveAmount = amount

        if self.blockedFront:
            self._bump_turn((random.random() - 0.5) * 0.8)
            return
        if amount == 0.0:
            return

        SUBSTEPS = 2
        sub_dx = math.cos(self.direction) * amount / SUBSTEPS
        sub_dy = math.sin(self.direction) * amount / SUBSTEPS
        wall = self.colony.WALL_DENSITY
        terrain = self.colony.terrainGrid
        cw = self.colony.width
        ch = self.colony.height

        cx, cy = self.x, self.y
        for _ in range(SUBSTEPS):
            nx = cx + sub_dx
            ny = cy + sub_dy

            # Grid clamp
            if nx < 0:
                nx = 0
            elif nx >= cw:
                nx = cw - 0.01
            if ny < 0:
                ny = 0
            elif ny >= ch:
                ny = ch - 0.01

            # Only check terrain when crossing into a new cell
            if int(nx) != int(cx) or int(ny) != int(cy):
                if terrain.GetVal(int(nx), int(ny)) == wall:
                    # Hit a wall mid-step: stop here and deflect
                    self._bump_turn((random.random() - 0.5) * 0.8)
                    break

            cx, cy = nx, ny

        self.x = cx
        self.y = cy
        # NOTE: FarthestTraveled is updated once per frame in AntColony.update()

    def turn(self, direction):
        """turn() : brain output - add to this step's turn (applied once,
        clamped, at the end of the brain pass; see _apply_turn) """
        self._turn_acc += direction

    def _bump_turn(self, amount):
        """Immediate random deflection when walking into a wall or map edge."""
        self.direction = (self.direction + amount) % TWO_PI


class SpatialFoodIndex:
    """Spatial hash for O(1) nearest food lookup instead of O(r²) spiral search"""
    
    def __init__(self, width, height, bucket_size=10):
        self.bucket_size = bucket_size
        self.width = width
        self.height = height
        self.buckets_x = (width + bucket_size - 1) // bucket_size
        self.buckets_y = (height + bucket_size - 1) // bucket_size
        # Each bucket is a set of (x, y) food positions
        self.buckets = [[set() for _ in range(self.buckets_y)] for _ in range(self.buckets_x)]
    
    def _get_bucket(self, x, y):
        """Get bucket indices for a world position"""
        bx = max(0, min(x // self.bucket_size, self.buckets_x - 1))
        by = max(0, min(y // self.bucket_size, self.buckets_y - 1))
        return bx, by
    
    def add(self, x, y):
        """Add a food position to the spatial index"""
        bx, by = self._get_bucket(x, y)
        self.buckets[bx][by].add((x, y))
    
    def remove(self, x, y):
        """Remove a food position from the spatial index"""
        bx, by = self._get_bucket(x, y)
        self.buckets[bx][by].discard((x, y))
    
    def find_nearest(self, x, y, max_radius):
        """
        Find nearest food within max_radius using Chebyshev distance (ring-based).
        Returns [fx, fy] or [-1, -1] if no food found.
        
        Uses Chebyshev distance (max(|dx|,|dy|)) to match the original spiral
        search behavior where rings are square, not circular.
        """
        bx, by = self._get_bucket(x, y)
        
        # Maximum bucket radius to search
        max_bucket_radius = (max_radius + self.bucket_size - 1) // self.bucket_size
        
        best_dist = max_radius  # Chebyshev distance
        best_food = None
        
        # Search in expanding rings of buckets for early termination
        for ring in range(max_bucket_radius + 1):
            # Early termination: if best food found and the ring's minimum 
            # possible distance is greater than our best, we're done
            if best_food is not None:
                ring_min_dist = max(0, (ring - 1) * self.bucket_size)
                if ring_min_dist >= best_dist:
                    break
            
            # Search all buckets at this ring distance
            for dbx in range(-ring, ring + 1):
                for dby in range(-ring, ring + 1):
                    # Only check perimeter of the ring (not interior, already checked)
                    if ring == 0 or abs(dbx) == ring or abs(dby) == ring:
                        check_bx = bx + dbx
                        check_by = by + dby
                        
                        # Bounds check for bucket indices
                        if 0 <= check_bx < self.buckets_x and 0 <= check_by < self.buckets_y:
                            # Check all food in this bucket
                            for fx, fy in self.buckets[check_bx][check_by]:
                                # Use Chebyshev distance to match spiral search
                                dist = max(abs(fx - x), abs(fy - y))
                                if dist < best_dist:
                                    best_dist = dist
                                    best_food = [fx, fy]
                                    # Very early exit: if food is at same position
                                    if dist == 0:
                                        return best_food
        
        return best_food if best_food else [-1, -1]
    
    def find_any_in_range(self, x, y, max_radius):
        """
        Find ANY food within max_radius (not necessarily nearest).
        Returns [fx, fy] or [-1, -1] if no food found.
        
        Uses Chebyshev distance to match original spiral search behavior.
        """
        bx, by = self._get_bucket(x, y)
        
        # Maximum bucket radius to search
        max_bucket_radius = (max_radius + self.bucket_size - 1) // self.bucket_size
        
        # Search buckets in expanding rings, return first food found in range
        for ring in range(max_bucket_radius + 1):
            for dbx in range(-ring, ring + 1):
                for dby in range(-ring, ring + 1):
                    # Only check perimeter of the ring (not interior)
                    if ring == 0 or abs(dbx) == ring or abs(dby) == ring:
                        check_bx = bx + dbx
                        check_by = by + dby
                        
                        if 0 <= check_bx < self.buckets_x and 0 <= check_by < self.buckets_y:
                            for fx, fy in self.buckets[check_bx][check_by]:
                                # Chebyshev distance matches spiral ring search
                                dist = max(abs(fx - x), abs(fy - y))
                                if dist < max_radius:
                                    return [fx, fy]
        
        return [-1, -1]
    
    def clear(self):
        """Clear all food from the spatial index"""
        for bx in range(self.buckets_x):
            for by in range(self.buckets_y):
                self.buckets[bx][by].clear()


class WorldGrid:
    """
    A grid to hold stuff like food, walls, pheromones, etc.
    Uses Python lists for fast single-element access.
    Maintains an active_cells set for efficient iteration.
    
    Empty cells are represented by 0 (numeric zero).
    Out-of-bounds queries return False for compatibility.
    """
    def __init__(self, width, height):
        self.width = width
        self.height = height
        # Use Python lists - faster for single-element access than NumPy
        self.grid = [[0] * height for _ in range(width)]
        # Track active cells for O(k) listing instead of O(width*height)
        self.active_cells = set()
        # Running total of all cell values so sumValues() is O(1) instead of
        # O(active cells). Every mutator below keeps it in sync.
        self.total = 0

    def RemoveVal(self, x, y):
        """ remove a value from the grid """
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False
        if self.grid[x][y] == 0:
            return False
        self.total -= self.grid[x][y]
        self.grid[x][y] = 0
        self.active_cells.discard((x, y))
        return True

    def DecrementVal(self, x, y, amount=1):
        """ decrement a numeric value from the grid (for food stacking) """
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False

        current_val = self.grid[x][y]
        if current_val == 0:
            return False

        new_val = current_val - amount
        if new_val <= 0:
            self.total -= current_val
            self.grid[x][y] = 0
            self.active_cells.discard((x, y))
        else:
            self.total -= amount
            self.grid[x][y] = new_val
        return True

    def IncrementVal(self, x, y, amount=1):
        """ increment a numeric value in the grid (for food stacking) """
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return
        self.grid[x][y] += amount
        self.total += amount
        self.active_cells.add((x, y))

    def SetVal(self, x, y, val):
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return
        self.total += val - self.grid[x][y]
        self.grid[x][y] = val
        # Track active cells
        if val and val != 0:
            self.active_cells.add((x, y))
        else:
            self.active_cells.discard((x, y))

    def GetVal(self, x, y):
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False
        return self.grid[x][y]
    
    def Clear(self):
        for row in self.grid:
            for j in range(len(row)):
                row[j] = 0
        self.active_cells.clear()
        self.total = 0

    def listActive(self):
        """ Return list of active cells - O(active_count) """
        return [[x, y, self.grid[x][y]] for x, y in self.active_cells]

    def sumValues(self):
        """ Return total sum of all values in active cells - O(1) """
        return self.total

    def decayAll(self, decay_rate):
        """
        Decay all active cells by decay_rate.
        Cells that fall to 0 or below are removed.
        """
        if not self.active_cells:
            return

        # Decay active cells and track which ones to remove
        cells_to_remove = []
        for x, y in self.active_cells:
            old_val = self.grid[x][y]
            new_val = old_val - decay_rate
            if new_val <= 0:
                self.total -= old_val
                self.grid[x][y] = 0
                cells_to_remove.append((x, y))
            else:
                self.total -= decay_rate
                self.grid[x][y] = new_val

        # Remove decayed cells from active set
        for cell in cells_to_remove:
            self.active_cells.discard(cell)

class AntColony:
    def __init__(self, _screenSize, _maxAnts, _tileSize, isPi=False):
        self.maxAnts = _maxAnts
        self.isPi = isPi
        self.ants = []
        #hive pos is 80percent in the corner right
        self.screenSize = _screenSize
        self.FollowNextAnt = False
        self.brainDebugEnabled = False  # Track if brain debug mode is toggled on
        #40 pixels per tile
        self.TileSize = _tileSize
        GridSize = [int(self.screenSize[0]/self.TileSize), int(self.screenSize[1]/self.TileSize)]
        
        self.foodGrid = WorldGrid(GridSize[0], GridSize[1])
        self.terrainGrid = WorldGrid(GridSize[0], GridSize[1])
        # Dual pheromone system: separate grids for nest-seeking and food-seeking pheromones
        self.nestPheromoneGrid = WorldGrid(GridSize[0], GridSize[1])  # Dropped by ants NOT carrying food (paths to nest)
        self.foodPheromoneGrid = WorldGrid(GridSize[0], GridSize[1])  # Dropped by ants carrying food (paths to food)
        self.width = GridSize[0]
        self.height = GridSize[1]
        
        # Pre-cached max diagonal distance for sensor calculations (avoid recomputing every frame)
        self.max_diagonal = math.hypot(self.width, self.height)

        # Pheromone deposit reach: strength falls linearly to 0 over this many
        # cells of distance from the source. Tied to the world diagonal so
        # trails span the whole map no matter its size (small floor for tiny
        # test worlds).
        self.pheromoneDepositRange = max(60.0, self.max_diagonal)
        
        # Spatial index for O(1) food lookup instead of O(r²) spiral search
        self.foodSpatialIndex = SpatialFoodIndex(GridSize[0], GridSize[1], bucket_size=10)
        
        # Calculate field scale factor for food quantities
        # Base reference: 90x90 grid = 8100 tiles (typical for 1000x1000 screen with 11px tiles)
        self.fieldArea = self.width * self.height
        self.fieldScaleFactor = self.fieldArea / 8100.0
        
        # Scale maxFood based on field size
        self.maxFood = int(4000 * self.fieldScaleFactor)
        self.maxFood = max(100, self.maxFood)  # Minimum 100 food
        
        # Food search radius scales with grid size - smaller grids use smaller radius
        # Base: radius 10 for 90x90 grid, scale down for smaller grids
        minDimension = min(self.width, self.height)
        # self.foodSearchRadius = max(3, min(10, minDimension // 9))
        self.foodSearchRadius = 10  # Keep it constant for now

        # Minimum distance food may spawn from the hive (tiles). Keeps food from
        # spawning right on top of the nest. Pi mode lowers this (smaller screen)
        # so food can be placed closer - see the Pi setup in Game.__init__.
        self.minFoodHiveDist = 25

        # Life budget scales with world size. Base life (200) and the cap
        # (500) were tuned on the 125-tile world; on a 250-tile world a
        # newborn's first-food search reached only ~50 tiles (p99) while the
        # far field sat 100-200 tiles out, so it could never be discovered.
        # Linear in world dimension, clamped to [1, 3]: 125-tile worlds and
        # the Pi are unchanged; 250 gets 400 / 1000. Food refills (+250
        # pickup, +150 deliver) deliberately do NOT scale - scaling those is
        # how you recreate the immortal-herd freeze seen on the Pi.
        # Life lost entering a cell of maximum-density dirt (scales linearly
        # with density). Was density/2 = up to 75 life per cell, out of a
        # 200-400 budget: a few cells of heavy dirt killed an ant outright,
        # which penned colonies into the dug-out area round the nest (clearing
        # the dirt tripled a champion colony's range and doubled deliveries).
        # Dirt should slow ants and shape paths, not execute explorers.
        self.terrainMaxLifeCost = 8.0

        # Evaluation switches (see evaluate.py). curriculumEnabled=False pins
        # food at the full minimum distance with no helper drops near the
        # nest; pheromoneBlind=True zeroes every ant's pheromone senses.
        self.curriculumEnabled = True
        self.pheromoneBlind = False
        self.blindNestScent = False   # ants cannot smell the nest scent
        self.blindFoodScent = False   # ants cannot smell the food scent
        # homeSenseEnabled=False removes the built-in compass and distance
        # to the nest (inputs hiveDir, hiveDist read 0). The only way home is
        # then the nest scent other ants laid on their way out.
        self.homeSenseEnabled = True
        # Colony-level foraging counters (whole run)
        self.statPickups = 0
        self.statDeliveries = 0
        self.statDeliverDistSum = 0.0
        self.statDeliverDistMax = 0.0
        self.statFarDeliveries = 0   # food picked up beyond farDeliveryDist tiles
        self.farDeliveryDist = 25

        self.lifeScale = max(1.0, min(3.0, min(self.width, self.height) / 125.0))
        self.baseLife = 200 * self.lifeScale
        self.lifeCap = 500 * self.lifeScale

        # Bootstrap curriculum, PER EPOCH: until some ant has completed
        # bootstrapFoodTarget pickups since the current world began, food may
        # spawn as close as bootstrapFoodDist tiles from the nest. A random
        # walker covers ~14 tiles in its 200-step base life, so the normal
        # 25-tile distance is unreachable without help - fitness stays zero
        # and there is nothing for selection to work on. Close food gives a
        # climbable gradient; once foraging is proven IN THIS WORLD, the
        # normal distance applies. The counter resets on every world reset,
        # so each "natural disaster" is a survivable re-bootstrap exam:
        # lineages that recover fastest across many worlds are the
        # generalists. (epochTopFood is measured as FoodConsumed deltas since
        # the epoch began, so ants that survive a reset are graded only on
        # what they gather in the new world.)
        self.bootstrapFoodDist = 7
        self.bootstrapFoodTarget = 5
        self.epochTopFood = 0
        self._curriculumDistShown = 0  # last announced walk-out distance
        # Curriculum thermostat: colony-wide delivery silence walks the ladder
        # back down (1 epochTopFood per 1500 steps after 3000 silent steps).
        # Without it the walk-out is a one-way ratchet: run 8cafddef boomed,
        # ratcheted food out to full distance, collapsed, and the bootstrap
        # clusters - placed at the ratcheted distance - stayed unreachable
        # for cold ants forever.
        self.lastDeliveryStep = 0
        self._lastCurriculumDecay = 0

        # Terrain thinning around the nest. Within hiveClearRadius the ground is
        # left as open air; between hiveClearRadius and hiveSoftRadius the terrain
        # density is scaled up linearly from 0 to full, so the nest is never
        # surrounded by heavy soil. Desktop uses a modest ring too: a terrain
        # roll that sealed the nest in max-density slabs permanently killed a
        # proven-viable monoculture colony (run 9d260af8). Pi widens both.
        self.hiveClearRadius = 5
        self.hiveSoftRadius = 12

        # Terrain noise shape (see _generate_terrain). Higher frequency =
        # smaller, more turbulent dirt islands; higher empty bias = sparser
        # coverage. Defaults preserve the desktop look.
        self.terrainPatchFrequency = 0.1
        self.terrainEmptyBias = 0.3

        # Dirt-erosion world reset: fires when remaining diggable dirt drops
        # below this fraction of the starting amount. Desktop uses a much
        # harder threshold (6% remaining = 94% dug) - at desktop ant counts the
        # old 60% threshold reset the world (and its pheromone trail network)
        # every ~18k steps, which kept cold-start colonies from ever
        # establishing foraging. Pi keeps the original 60%.
        self.dirtResetRemainingFrac = 0.06

        # Pi mode: smaller screen, so let food spawn closer to the hive and keep a
        # wider, thinned ring of soft soil around the nest (never heavy soil).
        # Set here (before create_world() generates terrain) so the very first
        # world already reflects it, not just after a reset.
        if self.isPi:
            self.minFoodHiveDist = 7
            self.hiveClearRadius = 6
            self.hiveSoftRadius = 16
            # More turbulent terrain: the 20x80 field is tiny, so default-size
            # noise patches (~11 tiles) cover half the screen in solid dirt.
            # Triple the frequency for small scattered islands, and bias a bit
            # more empty so open corridors run between them.
            self.terrainPatchFrequency = 0.3
            self.terrainEmptyBias = 0.45
            # Pi worlds are tiny and dig out fast - keep the original reset point
            self.dirtResetRemainingFrac = 0.6
            # Keep a lot more food on the field so the small Pi world looks busy
            # (both the cap and the 50% replenish floor scale from maxFood).
            # Raised again by request; food stacks per cell so the cap can exceed
            # the tile count. Trade-off: more food = less starvation, so fewer
            # ants die and the step rate drops - the dirt-erosion reset keeps the
            # world turning over. See the antz-pi-food-saturation note.
            self.maxFood = min(int(self.maxFood * 3), int(self.fieldArea * 1.3))

        # Max terrain density - higher = blocks take longer to dig through
        # At 0.5 reduction per ant, max density of 50 requires 100 ants to fully clear
        self.maxTerrainDensity = 150
        
        # Special wall value - impassable terrain that can't be dug through
        self.WALL_DENSITY = -1
        
        print(f'Field size: {self.width}x{self.height} = {self.fieldArea} tiles, scale factor: {self.fieldScaleFactor:.2f}, maxFood: {self.maxFood}, searchRadius: {self.foodSearchRadius}')

        # self.hivePos = [int(GridSize[0]*0.5), int(GridSize[1]*0.5)]
        self.hivePos = self._randomHivePos()
        #the upper right corner is the tricky spot to lets put it there
        # self.hivePos = [int(GridSize[0]*0.1), int(GridSize[1]*0.1)]
        
        self.StartTime = time.time()
        
        # Mutation rate: fraction of synapses to change per mutation (0.0-1.0)
        self.mutationRate = 0.2
        
        # Unique run ID for this simulation instance (used in save filenames)
        import uuid
        self.runID = uuid.uuid4().hex[:8]  # 8-character unique ID
        print(f"Run ID: {self.runID}")

        # In-memory ring buffer of recent death records for the L-key lifeline view.
        # Capped to bound memory; older entries drop off.
        self.deathLifeRecords = []
        self.deathLifeMax = 500 if isPi else 5000
        # Well-fed ants can live for days, and each keeps a list of its pickups
        # and deliveries. The Pi keeps only the newest ones (0 = keep all).
        self.lifeEventsMax = 200 if isPi else 0

        # Per-death log: one JSONL line per ant death for post-hoc analysis.
        # Format per line: {step, antID, food_consumed, lifespan, fitness_final,
        #                   fitness_breakdown, brain_size, brain_hash, ...}
        try:
            if not DEATH_LOG_ENABLED:
                raise RuntimeError('disabled')
            death_log_dir = antz_paths.DEATHS
            os.makedirs(death_log_dir, exist_ok=True)
            self.deathLogPath = os.path.join(death_log_dir, f'{self.runID}.jsonl')
            self.deathLogFile = open(self.deathLogPath, 'a', encoding='utf-8')
            self._deathsSinceFlush = 0
            print(f"Death log: {self.deathLogPath}")
        except Exception as e:
            if DEATH_LOG_ENABLED:
                print(f"Failed to open death log: {e}")
            self.deathLogFile = None
            self._deathsSinceFlush = 0
        
        self.BestAnts = []
        self.LastBestAnts = []
        
        # Load-mode tracking for reintroducing loaded ants
        self.loadMode = False
        self.loadedAntBrains = []
        self.loadedAntInjectChance = 0.25

        # Monoculture test mode: when set to a brain (list of synapses), the whole
        # colony is seeded with clones of just this one brain and evolution is
        # switched off (no mutation/crossover/stagnation churn) so a single best
        # brain can be observed in a clean sim. See LoadSingleBrain + Repopulate.
        self.monoBrain = None

        # Evolution by families (families.py). When set, it decides which
        # brains exist: no per-ant leaderboard, crossover or stagnation churn.
        self.families = None
        
        self.TopPheromone = 0

        self.LastSave = time.time()
        
        self.UpdateTime = 0
        
        self.totalCreatedAnts = 0
        self.totalDeadAnts = 0
        self.topFoodFound = 0
        self.totalSteps = 0
        self.initialWallCount = 0  # Set by _generate_walls; used to trigger reset on >50% wall erosion
        self.initialDirt = 0  # Total diggable dirt at world gen; triggers reset when >40% is dug away

        # Stagnation detection variables
        self.lastLeaderboardChangeStep = 0  # Step when leaderboard last changed
        self.stagnationThreshold = 50000  # Steps without improvement before triggering evolution adjusters
        self.lastTopFitness = 0  # Track the best fitness achieved
        self.lastLowestLeaderboardFitness = 0  # Track the lowest fitness on the leaderboard
        self.stagnationCount = 0  # Consecutive stagnation firings; resets on real improvement
        self._prevLeaderboardSize = 0  # For detecting leaderboard growth (stagnation timer)
        
        # Battery level tracking for Pi mode
        self.batteryLevel = 0
        self.lastBatteryUpdate = 0
        self.batteryUpdateInterval = 10  # Update every 10 seconds
        
        # Path mode flag - only store ant history when enabled
        self.pathMode = False
        self.foodEatenPositions = []  # Track where food was picked up (for path mode visualization)

        # Cached terrain render layer (see drawAnts): rebuilt at most every 30
        # draws, invalidated on world reset.
        self._terrainSurf = None
        self._terrainSurfAge = 0

        # --- Path recording -> SVG/PDF export for a pen/drawing machine ---
        # State machine: IDLE -> RECORDING (flag every newly spawned ant) ->
        # DRAINING (stopped flagging; wait for all flagged ants to finish their
        # FULL life) -> save. Because only ants BORN during RECORDING are
        # captured, every exported path is a complete birth-to-death run - never
        # a partial "second half" of an ant that was already wandering.
        self.recording = False        # actively flagging newly spawned ants
        self.recordDraining = False   # stopped; waiting for in-flight ants to die
        self.recordedPaths = []       # finalized polylines: list of [x, y] world coords
        self.recordLiveCount = 0      # recorded ants still alive (save fires at 0)
        self.recordSession = 0        # increments per recording; used in the filename
        self.recordStartStep = 0
        self.recordMinPoints = 3      # drop degenerate paths (barely moved before dying)
        self.recordPointCap = 4000    # per-ant safety cap so a stuck ant can't bloat memory
        self.recordMaxPaths = 200000  # hard ceiling: auto-stop-and-save to avoid runaway RAM
        
        # World reset settings - regenerate terrain and move hive periodically
        self.worldResetInterval = 0  # Steps between world resets (0 = disabled)
        self.lastWorldReset = 0  # Step when world was last reset
        
        # Cache fonts for performance (avoid creating font objects in draw loops)
        self._font_tiny = None   # Size 12 - for food count labels
        self._font_small = None  # Size 20 - for debug info
        self._font_medium = None # Size 26 - for FPS display
        self._font_mono = None   # Monospace size 12 - for stats
        
        # Timeline overlay system for fitness tracking
        self.fitnessHistory = []  # List of fitness snapshots over time (saved when saveData is called)
        self.timelinePinned = False  # G key: toggle the bottom fitness graph (keypress only)
        self.displayScale = 1.0  # render-px per window-px; >1 when the window is scaled down
                                 # (multiply window mouse coords by this to get render coords)
        self.leaderboardVisible = False  # B key: show the top-ants leaderboard (keypress only - the old
                                         # mouse-hover trigger fired accidentally and, in trail mode,
                                         # ghosted the popup into the canvas and timelapse captures)
        
        # Hover info display tracking (click to show, auto-hide after timeout)
        self.hoverClickTime = 0  # Timestamp of last mouse click for hover
        self.hoverTimeout = 3.0  # Seconds to show hover info after click
        
        # Diagnostic report tracking
        self.lastReportStep = 0  # Step when last report was generated

        self.create_world()
        
                 
    def _get_font(self, size):
        """Get cached font, lazily initializing if needed"""
        if size == 12:
            if self._font_tiny is None:
                self._font_tiny = pygame.font.Font(None, 12)
            return self._font_tiny
        elif size == 20:
            if self._font_small is None:
                self._font_small = pygame.font.Font(None, 20)
            return self._font_small
        elif size == 26:
            if self._font_medium is None:
                self._font_medium = pygame.font.Font(None, 26)
            return self._font_medium
        elif size == 'mono':
            if self._font_mono is None:
                self._font_mono = pygame.font.SysFont('monospace', 12)
            return self._font_mono
        else:
            # Fallback for unknown sizes
            return pygame.font.Font(None, size)
    
    def WorldToScreen(self, apos):
        ax = apos[0]/self.width * self.screenSize[0]
        ay = apos[1]/self.height * self.screenSize[1]
        return (ax, ay)

    def ScreenToWorld(self, screen_pos):
        """Convert screen coordinates to world grid coordinates"""
        wx = int(screen_pos[0] / self.screenSize[0] * self.width)
        wy = int(screen_pos[1] / self.screenSize[1] * self.height)
        # Clamp to grid bounds
        wx = max(0, min(wx, self.width - 1))
        wy = max(0, min(wy, self.height - 1))
        return (wx, wy)

    def toggleBrainDebug(self):
        """Toggle brain debug mode. Only one ant can be in debug at a time."""
        # Toggle the enabled state
        self.brainDebugEnabled = not self.brainDebugEnabled
        
        if not self.brainDebugEnabled:
            # Turn off debug mode for any ant that has it
            for ant in self.ants:
                if ant.DebugBrain:
                    ant.DebugBrain = False
            print("Brain debug mode: OFF")
        else:
            # Turn on debug mode - pick an ant
            self.selectNewDebugAnt()
    
    def selectNewDebugAnt(self):
        """Select a new ant for brain debugging (used when debug mode is enabled)."""
        if len(self.ants) > 0:
            chosen_ant = random.choice(self.ants)
            chosen_ant.DebugBrain = True
            print(f"Brain debug: Ant ID {chosen_ant.antID[0]}")
        else:
            print("No ants available for brain debug")

    def add_ant(self, brain=None, startP=None):
        ant = Ant(self)
        antID = [self.totalCreatedAnts, 0, -1]
        self.totalCreatedAnts += 1
        if self.FollowNextAnt:
            ant.DebugBrain = True
            self.FollowNextAnt = False
        
        ant.x = random.randint(0, self.width-1)
        ant.y = random.randint(0, self.height-1)
        if startP:
            ant.x = startP[0]
            ant.x += random.random() * 3
            ant.y = startP[1]
            ant.y += random.random() * 3
        # Random initial heading. Every ant used to be born facing due east
        # (direction 0), so identical brains probed the same corridor over and
        # over - 60% of a monoculture died at the same 35-39 tile dead end
        # while the rest of the field went unsearched. 360 degrees of spawn
        # headings turns the same genome into disk coverage instead of a ray.
        ant.direction = random.random() * TWO_PI
        
        
        
        if brain:
            # Normalize every synapse to the 6-element format (cached tanh) once
            # at creation, so RunBrain's hot loop never needs a per-synapse
            # len() check. Legacy 5-element synapses get their tanh appended.
            # The cached weight (6th element) is always recomputed, so files
            # saved under the old tanh rule load correctly.
            ant.brain = [(s[0], s[1], s[2], s[3], s[4], synapse_weight(s[3]))
                         for s in brain]
        else:
            antID[1] = 'N'
            ant.create_brain()  # Uses global MIN_BRAIN_SIZE and MAX_BRAIN_SIZE
        ant.antID = antID
        
        #load color
        ant.SetColor()

        self.ants.append(ant)

        # Flag this ant for the active recording session. Only ants born while
        # recording is live get captured, so their path is complete birth-to-death.
        if self.recording:
            if len(self.recordedPaths) >= self.recordMaxPaths:
                # Runaway guard: too many paths buffered - auto-stop and let it drain.
                print(f"[REC] Hit {self.recordMaxPaths} paths - auto-stopping to save.")
                self.recording = False
                self.recordDraining = True
            else:
                ant.recorded = True
                ant.recordPath = [[ant.x, ant.y]]
                self.recordLiveCount += 1

        return ant
        # print(f'added new ant with brain {ant.brain}')

    def add_food(self, pos=None, amount=1):
        """add to the food grid in a random spot"""
        foodX = random.randint(0, self.width-1)
        foodY = random.randint(0, self.height-1)

        if pos:
            foodX = pos[0]
            foodY = pos[1]
            
        # SKIP IF OUTSIDE BOUNDS
        if foodX < 0 or foodX >= self.width:
            return
        if foodY < 0 or foodY >= self.height:
            return

        # Don't place food on high-density terrain (density > half max)
        terrain_density = self.terrainGrid.GetVal(foodX, foodY)
        
        # Don't place food on rock blocks (value -1)
        if terrain_density == -1:
            return  # Rock block, no food here
        
        if terrain_density not in (0, False, None) and terrain_density > self.maxTerrainDensity / 3:
            return  # Too dense, no food here
        
        # Don't place food near the hive (curriculum-aware: this used to be a
        # hardcoded 15-tile floor that silently overrode closer settings)
        distToHive = math.hypot(foodX - self.hivePos[0], foodY - self.hivePos[1])
        if distToHive < self.effectiveMinFoodDist():
            return

        # Check if this is a new food location (not already in grid)
        was_empty = self.foodGrid.GetVal(foodX, foodY) in (0, False)
        
        # Use IncrementVal to stack food instead of SetVal
        self.foodGrid.IncrementVal(foodX, foodY, amount)
        
        # Add to spatial index if this is a new food location
        if was_empty:
            self.foodSpatialIndex.add(foodX, foodY)
 
    def _ensureNearFood(self):
        """Guarantee the curriculum ladder always has a rung: if no food exists
        within effectiveMinFoodDist()+8 tiles of the nest, deliberately place a
        small cluster in that ring. Random quadrant placement lands near the
        nest only ~4% of the time, so close food was a transient accident of
        the initial field fill - run f05fe66d starved at a 7-tile floor with
        no 7-tile food, and run 9d260af8 never recovered from a reset for the
        same reason. A floor is not a supply; this is the supply."""
        hx, hy = int(self.hivePos[0]), int(self.hivePos[1])
        minD = self.effectiveMinFoodDist()
        if self.foodSpatialIndex.find_any_in_range(hx, hy, minD + 8) != [-1, -1]:
            return
        # Try several angles; add_food itself enforces min distance, bounds,
        # and refuses dense terrain/walls, so bad spots just place fewer cells.
        for _ in range(8):
            ang = random.random() * TWO_PI
            r = minD + 1 + random.random() * 6
            cx = int(hx + math.cos(ang) * r)
            cy = int(hy + math.sin(ang) * r)
            placed = 0
            for _ in range(30):
                before = self.foodGrid.sumValues()
                self.add_food([cx + random.randint(-2, 2), cy + random.randint(-2, 2)],
                              amount=random.randint(2, 4))
                if self.foodGrid.sumValues() > before:
                    placed += 1
            if placed >= 5:
                print(f'[CURRICULUM] Bootstrap cluster placed ~{int(r)} tiles from nest ({placed} cells)')
                return

    def _randomHivePos(self):
        """Random nest position keeping a margin from the map edges, so the
        ring where close (curriculum) food can spawn is never half off-map
        and the nest can't sit against the perimeter wall. Margin adapts to
        small fields (Pi)."""
        margin = min(15, self.width // 4, self.height // 4)
        return [random.randint(margin, self.width - 1 - margin),
                random.randint(margin, self.height - 1 - margin)]

    def effectiveMinFoodDist(self):
        """Current minimum food-to-nest distance, honoring the per-epoch
        bootstrap curriculum. Food starts close (bootstrapFoodDist) and walks
        OUT gradually - +2 tiles for each food the epoch's top ant gathers
        beyond the target - capped at the normal minFoodHiveDist. The jump
        version (7 straight to 25 on graduation) collapsed a bootstrapped
        colony overnight: challenge must grow with proven competence, not
        ahead of it. World resets re-engage the curriculum from the start."""
        if not self.curriculumEnabled:
            return self.minFoodHiveDist
        if self.epochTopFood < self.bootstrapFoodTarget:
            return min(self.minFoodHiveDist, self.bootstrapFoodDist)
        walked = self.bootstrapFoodDist + (self.epochTopFood - self.bootstrapFoodTarget + 1) * 2
        return min(self.minFoodHiveDist, walked)

    def set_terrain(self, x, y, density):
        """Set terrain density at a position (0 to maxTerrainDensity scale)"""
        if 0 <= x < self.width and 0 <= y < self.height:
            # Clamp density to valid range
            density = max(0, min(self.maxTerrainDensity, density))
            if density > 0:
                self.terrainGrid.SetVal(x, y, density)
            else:
                self.terrainGrid.RemoveVal(x, y)

    def _generate_terrain(self):
        """Generate terrain with patches of similar density using multi-octave noise.
        
        Creates natural-looking terrain with large coherent regions, keeping area 
        around the hive clear. Used by both create_world() and reset_world().
        """
        max_d = self.maxTerrainDensity

        # Terrain patch size - lower frequency = larger patches.
        # Default 0.1 means patches roughly 11 tiles wide; Pi mode raises this
        # (smaller field) for smaller, more turbulent dirt islands.
        patch_frequency = self.terrainPatchFrequency
        empty_bias = self.terrainEmptyBias
        
        # Random phase offsets for this world (makes each world unique)
        phase_x = random.random() * 1000
        phase_y = random.random() * 1000
        
        for x in range(self.width):
            for y in range(self.height):
                # Calculate distance from hive
                dist_to_hive = math.hypot(x - self.hivePos[0], y - self.hivePos[1])

                # Keep the immediate area around the hive clear (open air)
                if dist_to_hive < self.hiveClearRadius:
                    continue  # Leave as 0 (open air)
                
                # Multi-octave noise for natural terrain patches
                # Octave 1: Large patches (primary structure)
                noise1 = math.sin((x + phase_x) * patch_frequency) * math.cos((y + phase_y) * patch_frequency)
                # Bias more empty
                noise1 -= empty_bias
                
                # Octave 2: Medium detail (secondary features)
                noise2 = math.sin((x + phase_x) * patch_frequency * 2.5) * math.cos((y + phase_y) * patch_frequency * 2.5) * 0.4
                
                # Octave 3: Small detail (texture)
                noise3 = math.sin((x + phase_x) * patch_frequency * 6) * math.cos((y + phase_y) * patch_frequency * 6) * 0.15
                
                # Combine octaves (-1 to 1 range)
                combined_noise = noise1 + noise2 + noise3
                
                # Map noise to density with AMPLIFIED range to create empty and max-density regions
                # Amplitude > 1 means some regions exceed bounds and get clamped to 0 or max
                # 3.8 = more truly empty and max-density patches
                amplitude = 3.8
                density = ((combined_noise + 1.55) / 3.1 * max_d - max_d/2) * amplitude + max_d/2
                
                # Add slight random variation for texture
                density += random.gauss(0, max_d * 0.05)
                
                # Clamp to valid range - creates flat empty and max-density patches
                density = max(0, min(max_d, density))

                # Soft-thin the ring just outside the clear zone so the nest is
                # never walled in by heavy soil. Scales density 0 -> full across
                # [hiveClearRadius, hiveSoftRadius]. No-op when the two are equal.
                if dist_to_hive < self.hiveSoftRadius and self.hiveSoftRadius > self.hiveClearRadius:
                    falloff = (dist_to_hive - self.hiveClearRadius) / (self.hiveSoftRadius - self.hiveClearRadius)
                    density *= max(0.0, min(1.0, falloff))

                # Only set non-zero densities (saves memory in sparse grid)
                if density > 0.5:
                    self.set_terrain(x, y, int(density))

    def _generate_walls(self):
        """Generate impassable walls to force pathfinding.
        
        Creates walls that ants cannot dig through, forcing them to learn 
        navigation around obstacles rather than brute-forcing straight lines.
        Includes perimeter walls, a center + pattern and random wall segments.
        """
        # Clear zone around hive - don't place walls within this radius
        hive_clear_radius = 10
        
        # Create perimeter walls (1 tile thick border around the entire map)
        # Top and bottom edges
        for x in range(self.width):
            # Skip if too close to hive
            if math.hypot(x - self.hivePos[0], 0 - self.hivePos[1]) > hive_clear_radius:
                self.terrainGrid.SetVal(x, 0, self.WALL_DENSITY)
            if math.hypot(x - self.hivePos[0], (self.height-1) - self.hivePos[1]) > hive_clear_radius:
                self.terrainGrid.SetVal(x, self.height - 1, self.WALL_DENSITY)
        # Left and right edges
        for y in range(self.height):
            if math.hypot(0 - self.hivePos[0], y - self.hivePos[1]) > hive_clear_radius:
                self.terrainGrid.SetVal(0, y, self.WALL_DENSITY)
            if math.hypot((self.width-1) - self.hivePos[0], y - self.hivePos[1]) > hive_clear_radius:
                self.terrainGrid.SetVal(self.width - 1, y, self.WALL_DENSITY)
        
        # Place the + pattern centered on the field
        center_x = self.width // 2
        center_y = self.height // 2
        
        # Wall dimensions - scale with field size
        arm_length = min(self.width, self.height) // 4  # Each arm is 1/4 of the smaller dimension
        wall_thickness = 2  # Walls are 2 tiles thick
        
        # Horizontal arm of the +
        for x in range(center_x - arm_length, center_x + arm_length + 1):
            for t in range(wall_thickness):
                y = center_y + t - wall_thickness // 2
                if 0 <= x < self.width and 0 <= y < self.height:
                    # Don't place walls too close to hive
                    dist_to_hive = math.hypot(x - self.hivePos[0], y - self.hivePos[1])
                    if dist_to_hive > hive_clear_radius:
                        self.terrainGrid.SetVal(x, y, self.WALL_DENSITY)
        
        # Vertical arm of the +
        for y in range(center_y - arm_length, center_y + arm_length + 1):
            for t in range(wall_thickness):
                x = center_x + t - wall_thickness // 2
                if 0 <= x < self.width and 0 <= y < self.height:
                    # Don't place walls too close to hive
                    dist_to_hive = math.hypot(x - self.hivePos[0], y - self.hivePos[1])
                    if dist_to_hive > hive_clear_radius:
                        self.terrainGrid.SetVal(x, y, self.WALL_DENSITY)
        
        # Generate random wall segments to break up straight-line paths
        # cover 40% of the field with walls
        num_random_walls = int(self.width * self.height * 0.004)
        wall_length_percent = 0.10  # Each wall is ~10% of width or height
        
        for _ in range(num_random_walls):
            # Randomly choose horizontal or vertical orientation
            is_horizontal = random.random() < 0.5
            
            if is_horizontal:
                # Horizontal wall: long in X, thin in Y
                wall_length = int(self.width * wall_length_percent)
                wall_thickness_rand = random.randint(2, 3)
                
                # Random starting position - allow walls to touch/extend past perimeter
                # Start can be negative (wall extends from edge) or go to the edge
                start_x = random.randint(-wall_length // 2, self.width - wall_length // 2)
                start_y = random.randint(0, self.height - wall_thickness_rand)
                
                # Check if this wall would be too close to hive at any point
                wall_center_x = start_x + wall_length // 2
                wall_center_y = start_y + wall_thickness_rand // 2
                dist_to_hive = math.hypot(wall_center_x - self.hivePos[0], wall_center_y - self.hivePos[1])
                
                if dist_to_hive > hive_clear_radius + wall_length // 2:
                    # Place the wall
                    for x in range(start_x, start_x + wall_length):
                        for y in range(start_y, start_y + wall_thickness_rand):
                            if 0 <= x < self.width and 0 <= y < self.height:
                                # Extra check for each tile distance to hive
                                tile_dist = math.hypot(x - self.hivePos[0], y - self.hivePos[1])
                                if tile_dist > hive_clear_radius:
                                    self.terrainGrid.SetVal(x, y, self.WALL_DENSITY)
            else:
                # Vertical wall: thin in X, long in Y
                wall_length = int(self.height * wall_length_percent)
                wall_thickness_rand = random.randint(2, 3)
                
                # Random starting position - allow walls to touch/extend past perimeter
                start_x = random.randint(0, self.width - wall_thickness_rand)
                start_y = random.randint(-wall_length // 2, self.height - wall_length // 2)
                
                # Check if this wall would be too close to hive at any point
                wall_center_x = start_x + wall_thickness_rand // 2
                wall_center_y = start_y + wall_length // 2
                dist_to_hive = math.hypot(wall_center_x - self.hivePos[0], wall_center_y - self.hivePos[1])
                
                if dist_to_hive > hive_clear_radius + wall_length // 2:
                    # Place the wall
                    for x in range(start_x, start_x + wall_thickness_rand):
                        for y in range(start_y, start_y + wall_length):
                            if 0 <= x < self.width and 0 <= y < self.height:
                                # Extra check for each tile distance to hive
                                tile_dist = math.hypot(x - self.hivePos[0], y - self.hivePos[1])
                                if tile_dist > hive_clear_radius:
                                    self.terrainGrid.SetVal(x, y, self.WALL_DENSITY)
        
        print(f"  • Walls generated: + pattern at ({center_x}, {center_y}) + {num_random_walls} random walls")
        # Snapshot wall count so we can detect when too many have eroded.
        self.initialWallCount = self._countWalls()
        print(f"  • Initial wall count: {self.initialWallCount}")

    def _countWalls(self):
        """Return the number of impassable wall tiles currently on the map."""
        wall = self.WALL_DENSITY
        count = 0
        for x, y in self.terrainGrid.active_cells:
            if self.terrainGrid.grid[x][y] == wall:
                count += 1
        return count

    def _sumDirt(self):
        """Return the total diggable dirt on the map (sum of positive terrain
        density). Walls (WALL_DENSITY = -1) and empty cells are ignored, so this
        tracks how much soil the ants have dug away over time."""
        total = 0.0
        for x, y in self.terrainGrid.active_cells:
            v = self.terrainGrid.grid[x][y]
            if v > 0:
                total += v
        return total

    def create_world(self):
        """Create the world with ants and varied terrain densities"""
        # Add initial ants
        for i in range(self.maxAnts):
            self.add_ant(brain=None, startP=self.hivePos)
        
        # Generate terrain
        self._generate_terrain()

        # Generate impassable walls in + pattern
        self._generate_walls()

        # Snapshot the diggable dirt so we can detect when ants have dug too much
        self.initialDirt = self._sumDirt()

    def reset_world(self, move_nest=False, reason="manual"):
        """Reset the world: regenerate terrain, clear pheromones, reset ants.
        The nest is relocated only when move_nest=True (stagnation resets) -
        erosion/manual resets keep it put so the colony's spatial knowledge
        and any evolving foraging equilibrium aren't destroyed with it.
        Each reset starts a new epoch: the bootstrap curriculum re-engages
        (food close until foraging is re-proven) and the reset is logged to
        dataSave/deaths/{runID}.resets.jsonl for lineage/recovery analysis."""
        print(f"[WORLD RESET] ({reason}) Regenerating terrain...")

        if move_nest:
            # Move the nest to a fresh random location (kept off map edges).
            # Done BEFORE terrain/wall generation so the cleared area forms
            # around the NEW hive, and before the ants are teleported onto it.
            self.hivePos = self._randomHivePos()
            print(f"  • Nest moved to {self.hivePos}")

        # Clear all grids
        self.terrainGrid.Clear()
        self.nestPheromoneGrid.Clear()
        self.foodPheromoneGrid.Clear()
        self.foodGrid.Clear()
        self.foodSpatialIndex.clear()

        # Regenerate terrain using shared helper
        self._generate_terrain()
        
        # Regenerate walls
        self._generate_walls()

        # Re-snapshot the diggable dirt for the fresh world
        self.initialDirt = self._sumDirt()

        # Invalidate the cached terrain render layer - the world changed
        self._terrainSurf = None

        # Reset all ants to new hive position
        for ant in self.ants:
            ant.x = self.hivePos[0] + random.random() * 3
            ant.y = self.hivePos[1] + random.random() * 3
            ant.direction = random.random() * 2 * math.pi
            ant.carryingFood = False
            ant.ClossestFood = [-1, -1]
            ant.prevCellX = -1
            ant.prevCellY = -1
            ant.foodPickupPos = None
            # The ant is being teleported to the new hive. If it's being recorded,
            # bank the path so far and start a fresh segment from the new spot -
            # otherwise the export would draw a straight line across the whole
            # canvas from its old position to the hive.
            if ant.recorded:
                self._finalizeRecordPath(ant, alive_after=True)

        # New epoch: re-engage the bootstrap curriculum. Snapshot every
        # surviving ant's food count so epoch performance is measured only on
        # what it gathers in the NEW world, then bring food back in close
        # until foraging is re-proven here.
        self.epochTopFood = 0
        self._curriculumDistShown = 0
        self.lastDeliveryStep = self.totalSteps      # fresh epoch gets a grace period
        self._lastCurriculumDecay = self.totalSteps
        for ant in self.ants:
            ant.epochFoodBase = ant.FoodConsumed
        print(f"  • Curriculum re-engaged: food from {self.effectiveMinFoodDist()} tiles "
              f"until an ant gathers {self.bootstrapFoodTarget} this epoch")

        # Log the reset so analysis can align lineages/foraging windows with
        # world changes instead of inferring them.
        try:
            os.makedirs(antz_paths.DEATHS, exist_ok=True)
            resets_path = os.path.join(antz_paths.DEATHS, f'{self.runID}.resets.jsonl')
            with open(resets_path, 'a') as rf:
                rf.write(json.dumps({"step": self.totalSteps, "reason": reason,
                                     "move_nest": move_nest,
                                     "hivePos": list(self.hivePos)}) + "\n")
        except Exception as e:
            print(f"  • Could not write reset log: {e}")

        # Update reset tracking. Reset stagnation timer too: a fresh world is a
        # fresh starting point, so the no-improvement clock should not carry over.
        self.lastWorldReset = self.totalSteps
        self.lastLeaderboardChangeStep = self.totalSteps

        print(f"  • Terrain regenerated with {len(self.terrainGrid.listActive())} blocks")
        print("[OK] World reset complete!")


    # ==================================================================
    # Path recording -> SVG/PDF export for a pen/drawing machine
    # ==================================================================
    def toggleRecording(self):
        """Start/stop recording ant movement paths (V key).

        IDLE  -> RECORDING : every ant spawned from now on is captured.
        RECORDING -> DRAINING : stop flagging new ants, but keep recording the
                                already-flagged ones until they all die, THEN
                                write the SVG + PDF.
        While DRAINING the toggle is ignored so a session can't be started on
        top of one that is still finishing its ants.
        """
        if self.recordDraining:
            print(f"[REC] Still finishing previous recording "
                  f"({self.recordLiveCount} ants alive, {len(self.recordedPaths)} "
                  f"paths banked) - toggle ignored.")
            return

        if not self.recording:
            self.recording = True
            self.recordSession += 1
            self.recordedPaths = []
            self.recordLiveCount = 0
            self.recordStartStep = self.totalSteps
            print(f"[REC *] Recording started (session {self.recordSession}). "
                  f"Ants spawned from now until you stop will be captured.")
        else:
            self.recording = False
            self.recordDraining = True
            print(f"[REC stop] Recording stopped. Draining {self.recordLiveCount} "
                  f"in-flight ants; the file saves once they all die.")
            if self.recordLiveCount <= 0:
                self._saveRecording()

    def _finalizeRecordPath(self, ant, alive_after=False):
        """Bank a recorded ant's accumulated path into recordedPaths.

        alive_after=True  : the ant lives on (world-reset teleport) - keep it
                            flagged and restart its segment from the current spot.
        alive_after=False : the ant died / was culled - unflag it and drop the
                            live counter, which triggers the pending save at 0.
        """
        if not ant.recorded:
            return
        if len(ant.recordPath) >= self.recordMinPoints:
            self.recordedPaths.append(ant.recordPath)
        if alive_after:
            ant.recordPath = [[ant.x, ant.y]]
        else:
            ant.recorded = False
            ant.recordPath = []
            self.recordLiveCount -= 1
            if self.recordDraining and self.recordLiveCount <= 0:
                self._saveRecording()

    def _saveRecording(self):
        """Write the buffered paths to SVG (for the plotter) + PDF, then reset."""
        self.recordDraining = False
        paths = [p for p in self.recordedPaths if len(p) >= self.recordMinPoints]
        self.recordedPaths = []
        if not paths:
            print("[REC] Nothing to save (no completed paths were captured).")
            return
        rec_dir = antz_paths.RECORDINGS
        try:
            os.makedirs(rec_dir, exist_ok=True)
            base = f"rec_{self.runID}_{self.recordSession:03d}"
            svg_path = os.path.join(rec_dir, base + ".svg")
            pdf_path = os.path.join(rec_dir, base + ".pdf")
            self._writeSVG(svg_path, paths)
            self._writePDF(pdf_path, paths)
            total_pts = sum(len(p) for p in paths)
            print(f"[REC saved] {len(paths)} paths / {total_pts} points:")
            print(f"          {svg_path}")
            print(f"          {pdf_path}")
        except Exception as e:
            print(f"[REC] Save FAILED: {e}")

    def _writeSVG(self, path, paths):
        """One SVG per recording. World tile coords map straight to the viewBox
        (SVG y-down matches world y-down). Physical size is in mm so the plotter
        has a real scale; rescale in your plotter software as needed."""
        w, h = float(self.width), float(self.height)
        sw = max(0.15, w / 800.0)  # stroke ~1px when rendered ~800px wide
        out = []
        out.append('<?xml version="1.0" encoding="UTF-8"?>')
        out.append(f'<svg xmlns="http://www.w3.org/2000/svg" '
                   f'width="{w:.1f}mm" height="{h:.1f}mm" '
                   f'viewBox="0 0 {w:.1f} {h:.1f}">')
        out.append(f'<g fill="none" stroke="black" stroke-width="{sw:.3f}" '
                   f'stroke-linejoin="round" stroke-linecap="round">')
        for p in paths:
            pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in p)
            out.append(f'<polyline points="{pts}"/>')
        out.append('</g>')
        # Hive marker on its own layer - delete this line if you don't want it plotted.
        hx, hy = self.hivePos
        out.append(f'<circle cx="{hx:.2f}" cy="{hy:.2f}" r="{max(1.0, w * 0.01):.2f}" '
                   f'fill="none" stroke="red" stroke-width="{sw:.3f}"/>')
        out.append('</svg>')
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(out))

    def _writePDF(self, path, paths):
        """Minimal dependency-free vector PDF (one page, stroked polylines).
        PDF origin is bottom-left / y-up, so world y is flipped. World is scaled
        so its longer side is ~720pt."""
        w, h = float(self.width), float(self.height)
        scale = 720.0 / max(w, h)
        pw, ph = w * scale, h * scale
        sw = max(0.3, scale * (w / 800.0))

        ops = [f"{sw:.3f} w", "1 J", "1 j", "0 0 0 RG"]  # width, round cap/join, black
        for p in paths:
            if len(p) < 2:
                continue
            x0, y0 = p[0]
            ops.append(f"{x0 * scale:.2f} {(h - y0) * scale:.2f} m")
            for x, y in p[1:]:
                ops.append(f"{x * scale:.2f} {(h - y) * scale:.2f} l")
            ops.append("S")
        content = ("\n".join(ops)).encode("latin-1", "replace")

        objs = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.2f} {ph:.2f}] "
             f"/Contents 4 0 R >>").encode("latin-1"),
            (b"<< /Length " + str(len(content)).encode("ascii") + b" >>\n"
             b"stream\n" + content + b"\nendstream"),
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = []
        for i, body in enumerate(objs, start=1):
            offsets.append(len(out))
            out += f"{i} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
        xref_pos = len(out)
        n = len(objs) + 1
        out += f"xref\n0 {n}\n".encode("ascii")
        out += b"0000000000 65535 f \n"
        for off in offsets:
            out += f"{off:010d} 00000 n \n".encode("ascii")
        out += (f"trailer\n<< /Size {n} /Root 1 0 R >>\n"
                f"startxref\n{xref_pos}\n%%EOF\n").encode("ascii")
        with open(path, "wb") as f:
            f.write(out)

    def Repopulate(self):
        """repopulate the ants with the best ants"""
        # print("Repopulating")
        # currentAnts = len(self.ants)

        # Monoculture test: keep refilling with clones of the one brain, no
        # evolution. Each ant gets its own copy so nothing is shared/mutated.
        if self.monoBrain is not None:
            while len(self.ants) < self.maxAnts:
                a = self.add_ant(brain=[list(s) for s in self.monoBrain],
                                 startP=self.hivePos)
                a.antID[1] = "L"
            return {'ants': len(self.ants), 'probbest': 1}

        if self.families is not None:
            self.families.populate()
            return {'ants': len(self.ants), 'probbest': 1}

        bestAntNum = len(self.BestAnts)
        leaderboard_not_full = bestAntNum < MAX_LEADERBOARD_SIZE
        
        if bestAntNum == 0:
            #just make new ants
            while len(self.ants) < self.maxAnts:
                if self.loadMode and leaderboard_not_full and self.loadedAntBrains:
                    if random.random() < self.loadedAntInjectChance:
                        if self._spawn_loaded_ant():
                            continue
                self.add_ant(brain=None, startP=self.hivePos)
            return {'ants':len(self.ants), 'probbest':0}
        #sort and trim the best ants to top 50 ants
        # self.BestAnts = sorted(self.BestAnts, key=lambda x: x["food"], reverse=True)
    
        #sort by fitness now, highest fitness first
        self.BestAnts = sorted(self.BestAnts, key=lambda x: x["fitness"], reverse=True)
        
        self.BestAnts = self.BestAnts[:MAX_LEADERBOARD_SIZE] #only keep the top ants
        
        # Check if leaderboard has improved by looking at the lowest fitness
        current_lowest_fitness = 0
        if len(self.BestAnts) >= MAX_LEADERBOARD_SIZE:  # Only check when leaderboard is full
            current_lowest_fitness = self.BestAnts[-1]["fitness"]  # Last ant has lowest fitness
            if current_lowest_fitness > self.lastLowestLeaderboardFitness:
                # Leaderboard has improved - new ants have pushed out weaker ones
                self.lastLowestLeaderboardFitness = current_lowest_fitness
                self.lastLeaderboardChangeStep = self.totalSteps
                self.stagnationCount = 0  # genuine progress breaks the escalation chain
                print(f"[LEADERBOARD IMPROVED] New minimum fitness: {current_lowest_fitness}")
        elif len(self.BestAnts) > self._prevLeaderboardSize:
            # Board not full yet: real GROWTH (a new qualifying brain) counts
            # as progress and resets the clock. Mere non-fullness must NOT
            # reset it - otherwise a colony stuck below 200 during a bust pins
            # the timer at zero forever and the escalation (cull, then world
            # reset on a second stagnation) can never fire. The cull is now
            # floored so detecting stagnation here can no longer wipe the board.
            self.lastLeaderboardChangeStep = self.totalSteps
        self._prevLeaderboardSize = len(self.BestAnts)
        
        probBest = .1
        
        # print(f'Best Ants: {self.BestAnts}')
        
        #create new ants from the best ants
        whileCount = 0
        while len(self.ants) < self.maxAnts:
            whileCount += 1
            if whileCount > 1000:
                print("Stuck in while loop during repopulate, breaking out")
                break
            
            # ant = Ant()
            bestAntScore = self.BestAnts[0]["food"]
            
            
            
            #make more new ants if the best ant score is less than 10
            
            # if bestAntScore < 30:
            #     probBest = 1-(bestAntScore / 60) # the higher the score, the more likely we add a best ant
            if bestAntScore < 1:
                probBest = .2
            elif bestAntScore < 5:
                probBest = .5
            elif bestAntScore < 10:
                probBest = .75
            elif bestAntScore < 15:
                probBest = .85
            elif bestAntScore < 20:
                probBest = .9
            elif bestAntScore < 25:
                probBest = .95
            else:
                probBest = .99
            
            if self.loadMode and leaderboard_not_full and self.loadedAntBrains:
                if random.random() < self.loadedAntInjectChance:
                    if self._spawn_loaded_ant():
                        continue

            if random.random() >= probBest: # if less than probBest, use evolved ants; otherwise add random
                self.add_ant(brain=None, startP=self.hivePos)
                # print("Adding random ant")
            else: # add a best ant or pick two best ants as parents
                if random.random() > 0.5: #fifty fifty chance to mutate the brain or parent
                    # print("Mutating")
                    randomInt = random.randint(0, len(self.BestAnts)-1)
                    # randomInt = random.randint(0, min(5, len(self.BestAnts)-1)) #only pick the top 5 ants
                
                    # this randInt is also a fractional of the length of the best ants
                    # Better ranked ants get more clones, but with gentler scaling
                    pickedFraction = randomInt / len(self.BestAnts)
                    antBonus = 1 - pickedFraction # 1.0 for top ant, 0.0 for bottom ant
                    # Linear scaling with small boost: top ant gets ~5 clones, bottom gets 1
                    antBonus = int(1 + antBonus * 4)  # Range: 1 to 5 clones
                    antBonus = max(1, min(antBonus, 5)) # Clamp between 1-5
                    #fitness
                    aFit = self.BestAnts[randomInt]["fitness"]
                    # print(f'Fitness: {aFit}, AntBonus: {antBonus}')
                    
                    bestPick = self.BestAnts[randomInt]
                    newBrain = bestPick["brain"].copy()
                    
                    newType = "CL" #clone
                    cloneID = -1
                    
                    if random.random() > 0.5: #mutate the brain or not
                        newType = "M" #mutate
                        newBrain = self.MutateBrain(newBrain)
                    # elif random.random() > 0.5: #shuffle the brain
                    #     newType = "S"
                    #     random.shuffle(newBrain) #shuffle the brain sequence so that the brain fires in a different order
                    else:
                        cloneID = bestPick["antID"][0]
                    
                    # print(f'Adding {antBonus} new ants, type : {newType}')
                    for i in range(antBonus): #ants higher in the list get more clones
                        newAnt = self.add_ant(brain=newBrain, startP=self.hivePos)
                        newAnt.antID[1] = newType# keep track of what type of ant it is
                        newAnt.antID[2] = cloneID # keep track of the clone id, the id of the ant that was cloned

                else:
                    #join two parents together
                    # need to prevent same parent from being chosen twice
                    # If only 1 best ant, can't do crossover - just clone/mutate instead
                    if len(self.BestAnts) < 2:
                        bestPick = self.BestAnts[0]
                        newBrain = self.MutateBrain(bestPick["brain"].copy())
                        newAnt = self.add_ant(brain=newBrain, startP=self.hivePos)
                        newAnt.antID[1] = "M"
                        continue
                    
                    p1Idx = random.randint(0, len(self.BestAnts)-1)
                    p2Idx = random.randint(0, len(self.BestAnts)-1)
                    while p1Idx == p2Idx:
                        p2Idx = random.randint(0, len(self.BestAnts)-1)
                    par1 = self.BestAnts[p1Idx]["brain"].copy()
                    par2 = self.BestAnts[p2Idx]["brain"].copy()
                    #select random parts of the brain from each parent
                    # Use max length to preserve brain complexity, fill missing with random parent choice
                    newBrain = []
                    maxLen = max(len(par1), len(par2))
                    for i in range(maxLen):
                        if i < len(par1) and i < len(par2):
                            # Both parents have this synapse - pick randomly
                            if random.random() > 0.5:
                                newBrain.append(par1[i])
                            else:
                                newBrain.append(par2[i])
                        elif i < len(par1):
                            # Only par1 has this synapse
                            newBrain.append(par1[i])
                        else:
                            # Only par2 has this synapse
                            newBrain.append(par2[i])
                    # print(f'Adding new ant from parents')
                    newAnt = self.add_ant(brain=newBrain, startP=self.hivePos)
                    newAnt.antID[1] = "CH" #child
        return {'ants':len(self.ants), 'probbest':probBest}            
    
    def ReplenishFood(self, quadrant, ammt):
        """add food to the grid"""
        # print("replenishing food")
        # print(f'quadrant: {quadrant}')
        # specific quadrant for each food every minute
        timeSinceStart = time.time() - self.StartTime
        #every 1 minute switch the food to a new quadrant
        # quadrant = int(timeSinceStart / 240) % 4

        quads = []
        for i in range(2):
            for j in range(2):
                quad = [[i*self.width/2, j*self.height/2], [i*self.width/2, (j+1)*self.height/2], [(i+1)*self.width/2, j*self.height/2], [(i+1)*self.width/2, (j+1)*self.height/2]]
                quads.append(quad)
        
        # Count TOTAL food quantity (including stacked food), not just cells with food
        totalFood = self.foodGrid.sumValues()

        if totalFood >= self.maxFood:
            return # already at max food
        
        whileCount = 0
        newFoodCount = 0
        while newFoodCount < ammt: # food scarcity produces more competition for food
            whileCount += 1
            if whileCount > 100:
                print("Stuck in while loop during food replenish, breaking out")
                #PICK A NEW QUADRANT
                quadrant = random.randint(0, 3)
                break
           
            #find a random spot in the quadrant
            qLeft = int(min(quads[quadrant][0][0], quads[quadrant][3][0]))
            qRight = int(max(quads[quadrant][0][0], quads[quadrant][3][0]))
            x = random.randint(qLeft, qRight)
            qBottom = int(min(quads[quadrant][1][1], quads[quadrant][2][1]))
            qTop = int(max(quads[quadrant][1][1], quads[quadrant][2][1]))
            y = random.randint(qBottom, qTop)
            foodPos = [x, y]
            
            #create small, dense clusters of food (tighter spread, more stacking)
            cluster_spread = 2  # Smaller spread = tighter clusters
            cluster_size = 30   # Fewer positions but more stacking
            for i in range(cluster_size):
                foodPosRand = [foodPos[0] + random.randint(-cluster_spread, cluster_spread), 
                               foodPos[1] + random.randint(-cluster_spread, cluster_spread)]
                #dont drop within 20 tiles of the hive
                #MUST BE WITHIN BOUNDS OF GRID
                if foodPosRand[0] < 0 or foodPosRand[0] >= self.width:
                    continue
                if foodPosRand[1] < 0 or foodPosRand[1] >= self.height:
                    continue
                distToHive = math.hypot(foodPosRand[0] - self.hivePos[0], foodPosRand[1] - self.hivePos[1])

                if distToHive > self.effectiveMinFoodDist():
                    # Only place food on low-density terrain (density <= half max)
                    terrain_density = self.terrainGrid.GetVal(foodPosRand[0], foodPosRand[1])
                    
                    # Skip rock blocks (value -1)
                    if terrain_density == -1:
                        continue
                    
                    if terrain_density in (0, False, None):
                        terrain_density = 0
                    
                    if terrain_density <= self.maxTerrainDensity / 2:
                        # Add 2-4 food per position for denser stacking
                        stack_amount = random.randint(2, 4)
                        self.add_food(foodPosRand, amount=stack_amount)
                        newFoodCount += stack_amount
                        # Check if we've hit max food (accounting for stacking)
                        if self.foodGrid.sumValues() >= self.maxFood:
                            return
        # print('food replenished')


    def MutateBrain(self, brain):
        """mutate the brain by changing values and/or structure (add/remove synapses)"""
        if len(self.ants) == 0:
            return brain
        
        # === STRUCTURAL MUTATIONS (add/remove synapses) ===
        # Uses global MIN_BRAIN_SIZE and MAX_BRAIN_SIZE
        
        # 15% chance to add a new synapse (brain growth)
        if random.random() < 0.15 and len(brain) < MAX_BRAIN_SIZE:
            # Create a new random synapse
            src = random.random() > 0.5
            dest = random.random() > 0.5
            if src:
                selectorSrc = random.randint(0, len(self.ants[0].InputSources) - 1)
            else:
                selectorSrc = random.randint(0, len(self.ants[0].neurons) - 1)
            if dest:
                selectorDst = random.randint(0, len(self.ants[0].OutputDestinations) - 1)
            else:
                selectorDst = random.randint(0, len(self.ants[0].neurons) - 1)
            frc = random.uniform(-1, 1)
            tanh_frc = synapse_weight(frc)  # cached effective weight
            new_synapse = (src, selectorSrc, selectorDst, frc, dest, tanh_frc)
            
            # Insert at random position to avoid always adding at end
            insert_pos = random.randint(0, len(brain))
            brain.insert(insert_pos, new_synapse)
        
        # 10% chance to remove a synapse (brain shrinkage)
        if random.random() < 0.10 and len(brain) > MIN_BRAIN_SIZE:
            remove_idx = random.randint(0, len(brain) - 1)
            brain.pop(remove_idx)
        
        # === VALUE MUTATIONS (existing behavior) ===
        
        if len(brain) == 0:
            return brain
            
        numChanges = random.randint(1, max(1, int(len(brain) * self.mutationRate)))
        for i in range(numChanges):
            idx = random.randint(0, len(brain) - 1)
            synapse = brain[idx]
            src, selectorSrc, selectorDst, frc, dest = synapse[:5]  # Handle both old and new format
            change = random.randint(0, 4)
            if change == 0:
                src = not src
                # Re-assign selectorSrc based on the new src value
                if src:
                    selectorSrc = random.randint(0, len(self.ants[0].InputSources) - 1)
                else:
                    selectorSrc = random.randint(0, len(self.ants[0].neurons) - 1)
            elif change == 1:
                # Change selectorSrc within the appropriate range
                if src:
                    selectorSrc = random.randint(0, len(self.ants[0].InputSources) - 1)
                else:
                    selectorSrc = random.randint(0, len(self.ants[0].neurons) - 1)
            elif change == 2:
                # Change selectorDst within the appropriate range
                if dest:
                    selectorDst = random.randint(0, len(self.ants[0].OutputDestinations) - 1)
                else:
                    selectorDst = random.randint(0, len(self.ants[0].neurons) - 1)
            elif change == 3:
                # frc = random.uniform(-1, 1)
                frc += random.gauss(0, 0.2)  # small random change to the force value
                frc = max(-1, min(frc, 1))  # clamp the force value between -1 and 1
            elif change == 4:
                dest = not dest
                # Re-assign selectorDst based on the new dest value
                if dest:
                    selectorDst = random.randint(0, len(self.ants[0].OutputDestinations) - 1)
                else:
                    selectorDst = random.randint(0, len(self.ants[0].neurons) - 1)
            tanh_frc = synapse_weight(frc)  # cached effective weight
            brain[idx] = (src, selectorSrc, selectorDst, frc, dest, tanh_frc)
        return brain

    def ApplyEvolutionAdjusters(self):
        """Apply various evolution adjusters to shake up stagnant population"""
        print("[STAGNATION DETECTED] Applying evolution adjusters...")
        self.stagnationCount += 1
        print(f"  • Consecutive stagnation #{self.stagnationCount}")

        # Remove up to 50% of the live population (never more). Keeping the
        # other half preserves continuity; the freed slots get refilled with
        # new random / mutated / hybrid ants below and by Repopulate.
        # (Previously this cleared ALL live ants - and set maxAnts=6000,
        # exploding the population against a fixed food supply.)
        if self.ants:
            remove_n = min(len(self.ants), self.maxAnts // 2)
            random.shuffle(self.ants)
            removed_slice = self.ants[:remove_n]
            self.ants = self.ants[remove_n:]
            # These ants are culled without passing through the death loop, so
            # bank any recorded paths here or the drain counter never reaches 0.
            for a in removed_slice:
                if a.recorded:
                    self._finalizeRecordPath(a, alive_after=False)
            print(f"  • Removed {remove_n} live ants (<=50% of maxAnts)")

        # Adjuster 1: Introduce completely new random ants (30% of population)
        new_random_ants = int(self.maxAnts * 0.3)
        print(f"  • Adding {new_random_ants} completely new random ants")
        for i in range(new_random_ants):
            self.add_ant(brain=None, startP=self.hivePos)
        
        # Adjuster 2: Increase mutation rate for existing best ants
        if len(self.BestAnts) > 0:
            print("  • Applying heavy mutations to best ant brains")
            for ant_data in self.BestAnts[:20]:  # Mutate top 20 best ants heavily
                original_brain = ant_data["brain"].copy()
                # Apply multiple mutations
                for _ in range(3):
                    original_brain = self.MutateBrain(original_brain)
                # Add the heavily mutated ant
                new_ant = self.add_ant(brain=original_brain, startP=self.hivePos)
                new_ant.antID[1] = "EM"  # Evolution Mutated
        
        # Adjuster 3: Create hybrid brains from random combinations
        if len(self.BestAnts) >= 4:
            print("  • Creating hybrid brains from random best ant combinations")
            for i in range(10):  # Create 10 hybrid ants
                # Pick 2-4 random best ants
                num_parents = random.randint(2, min(4, len(self.BestAnts)))
                parents = random.sample(self.BestAnts, num_parents)
                
                # Create hybrid brain by randomly selecting synapses from each parent
                min_brain_size = min(len(parent["brain"]) for parent in parents)
                hybrid_brain = []
                
                for synapse_idx in range(min_brain_size):
                    # Randomly pick which parent to take this synapse from
                    chosen_parent = random.choice(parents)
                    hybrid_brain.append(chosen_parent["brain"][synapse_idx])
                
                new_ant = self.add_ant(brain=hybrid_brain, startP=self.hivePos)
                new_ant.antID[1] = "HY"  # Hybrid
        
        # Cull the bottom half of the leaderboard so ants that score in the
        # CURRENT environment can take those slots. The bottom entries are
        # often stale 1-2-food brains that only scored when food happened to
        # spawn close and easy early on - dead weight in a changed world.
        # FLOORED at half the max board size: keep = max(len//2, MAX//2). A
        # full board (200) loses its weak bottom 100; the floor at 100 means
        # repeated firings can never cascade the board toward zero (the old
        # 200->100->...->1->0 wipeout bug). Sorted desc so the best survive.
        if len(self.BestAnts) > MAX_LEADERBOARD_SIZE // 2:
            self.BestAnts = sorted(self.BestAnts, key=lambda x: x["fitness"], reverse=True)
            keep = max(len(self.BestAnts) // 2, MAX_LEADERBOARD_SIZE // 2)
            removed = len(self.BestAnts) - keep
            self.BestAnts = self.BestAnts[:keep]
            print(f"  • Culled {removed} weak leaderboard entries (kept top {keep})")

        # On a SECOND consecutive stagnation, the gene shuffle alone clearly
        # isn't enough - the world itself may be in a dead-end layout. Reset
        # terrain/food/pheromones (hive stays) to force a fresh foraging
        # landscape. stagnationCount resets on genuine leaderboard improvement
        # (see Repopulate) so this only escalates within an unbroken slump.
        if self.stagnationCount >= 2:
            print("  • Second consecutive stagnation - resetting the world")
            self.reset_world(move_nest=True, reason="stagnation")
            self.stagnationCount = 0


        # Adjuster 4: Create completely new ants with completely new brains
        # # Adjuster 4: Randomize hive position to force new exploration
        # old_hive = self.hivePos.copy()
        # self.hivePos = [random.randint(0, self.width), random.randint(0, self.height)]
        # print(f"  • Moved hive from {old_hive} to {self.hivePos}")
        
        # # Adjuster 5: Clear some pheromone trails to encourage new pathfinding
        # active_phers = self.pheromoneGrid.listActive()
        # clear_count = int(len(active_phers) * 0.7)  # Clear 70% of pheromones
        # phers_to_clear = random.sample(active_phers, min(clear_count, len(active_phers)))
        # for pher in phers_to_clear:
        #     self.pheromoneGrid.RemoveVal(pher[0], pher[1])
        # print(f"  • Cleared {len(phers_to_clear)} pheromone trails")
        
        # Reset stagnation counter
        self.lastLeaderboardChangeStep = self.totalSteps
        self.lastLowestLeaderboardFitness = 0  # Reset so any leaderboard improvement will be detected
        print("[OK] Evolution adjusters applied! System should be less stagnant now.")
        return


    def isAtHive(self, ant):
        hiveRadius = 5
        distToHive = math.hypot(ant.x - self.hivePos[0], ant.y - self.hivePos[1])
        return distToHive < hiveRadius
            
    def update(self):
        self.totalSteps += 1
        # print("UPDATE SIM")
        
        # Update battery level for Pi mode every 10 seconds
        current_time = time.time()
        if PISUGAR_AVAILABLE and (current_time - self.lastBatteryUpdate) >= self.batteryUpdateInterval:
            self.lastBatteryUpdate = current_time  # before the read, so a failure also waits 10 s
            try:
                self.batteryLevel = pisugar.get_battery_level()
            except Exception as e:
                print(f"Error getting battery level: {e}")
                self.batteryLevel = 0
        
        if self.totalSteps % 100 == 0:
            print(f'Current Steps: {self.totalSteps}')

        #number of ants
        # print(f'Number of ants: {len(self.ants)}')
           
        startTime = time.time()
        
        # Single merged loop: precompute sensors + update each ant
        # (Reduces list iteration overhead vs two separate loops)
        for ant in self.ants:
            # Precompute sensor values first (eliminates redundant grid lookups in RunBrain)
            ant.precompute_sensors()
            
            # print(f'Ant: {ant.antID}')
            antPos = (int(ant.x), int(ant.y))
            #normal vector of the direction of the ant
            
            antDir = ant.direction % (2*math.pi)
            #check for NAN values
            if math.isnan(antDir):
                #reset the ant direction
                ant.direction = 0
            normVec = (math.cos(antDir), math.sin(antDir))
            # print(f'antPos: {antPos}, normVec: {normVec}')
            frontPos = (int(antPos[0] + normVec[0]), int(antPos[1] + normVec[1]))
            # print(f'frontPos: {frontPos}')
            #check for NAN values
            if math.isnan(frontPos[0]) or math.isnan(frontPos[1]):
                #reset the ant to the hive
                ant.x = self.hivePos[0]
                ant.y = self.hivePos[1]
                ant.direction = 0
            # Check bounds - world edges and walls are true blocking
            if frontPos[0] < 0 or frontPos[0] >= self.width:
                ant.blockedFront = True
            elif frontPos[1] < 0 or frontPos[1] >= self.height:
                ant.blockedFront = True
            else:
                # Check for impassable walls (WALL_DENSITY = -1)
                terrain_val = self.terrainGrid.GetVal(frontPos[0], frontPos[1])
                if terrain_val == self.WALL_DENSITY:
                    ant.blockedFront = True
                else:
                    # Terrain is traversable but has energy cost - not a true block
                    ant.blockedFront = False
            
            # Find closest food using spatial index - O(f_local) instead of O(r²)
            closestFood = [-1,-1]

            # Only search for food if ant is NOT carrying food.
            # The search runs every 2nd step per ant (staggered by ant ID) and
            # the previous target is reused in between - safe because the
            # consume path verifies the cell via DecrementVal, so a 1-step
            # stale target can never produce a phantom pickup.
            if not ant.carryingFood:
                if (self.totalSteps + ant.antID[0]) & 1:
                    closestFood = ant.ClossestFood
                else:
                    aX = int(ant.x)
                    aY = int(ant.y)
                    # Use spatial index for fast nearest-food lookup
                    closestFood = self.foodSpatialIndex.find_nearest(aX, aY, self.foodSearchRadius)

            # Always update ClossestFood - reset to [-1,-1] if no food nearby
            ant.ClossestFood = closestFood

            if self.isAtHive(ant):
                if ant.carryingFood:
                    ant.carryingFood = False
                    ant.life += 150  # Reward: keep ant alive to forage again
                    self.lastDeliveryStep = self.totalSteps  # curriculum thermostat signal

                    # === TRIP COMPLETION REWARD ===
                    # Base reward for completing the round trip. This is the winning
                    # strategy and must clearly out-pay any per-step trail bonus.
                    ant.add_fitness(500, "deliver_base")

                    # Bonus based on how far the food was from hive. Superlinear:
                    # 5/tile + 0.15/tile^2. With a purely linear bonus, two short
                    # trips always out-earned one long trip in the same time, so
                    # foraging never pushed outward while any near food existed.
                    # Per unit of trip time this curve now favours farther food
                    # (30 tiles: +285, 60: +840, 100: +2000), while curriculum-
                    # range trips (~7 tiles) are nearly unchanged.
                    pickup_distance = 0.0
                    if ant.foodPickupPos is not None:
                        pickup_distance = math.hypot(
                            ant.foodPickupPos[0] - self.hivePos[0],
                            ant.foodPickupPos[1] - self.hivePos[1]
                        )
                        distance_bonus = int(pickup_distance * 5 + 0.15 * pickup_distance * pickup_distance)
                        ant.add_fitness(distance_bonus, "deliver_distance")
                        ant.foodPickupPos = None  # Reset for next trip
                    # Event: [step, "deliver", pickup distance from nest in tiles]
                    ant.life_events.append([self.totalSteps, "deliver", int(pickup_distance)])
                    if self.lifeEventsMax and len(ant.life_events) > self.lifeEventsMax:
                        del ant.life_events[:self.lifeEventsMax // 2]
                    self.statDeliveries += 1
                    if ant.family is not None:
                        ant.family.deliveries += 1
                    self.statDeliverDistSum += pickup_distance
                    if pickup_distance > self.statDeliverDistMax:
                        self.statDeliverDistMax = pickup_distance
                    if pickup_distance >= self.farDeliveryDist:
                        self.statFarDeliveries += 1
            ant.pDirection = float(ant.direction)
            ant.RunBrain()

            # Track farthest distance from hive for the death-time exploration
            # bonus. Done once per frame here rather than inside every move()
            # call (which can fire dozens of times per RunBrain pass).
            fdist = math.hypot(ant.x - self.hivePos[0], ant.y - self.hivePos[1])
            if fdist > ant.FarthestTraveled:
                ant.FarthestTraveled = fdist
            
           
           
           
           # history saving - only in path mode
            if self.pathMode:
                lastknownPos = ant.posHistory[-1] if len(ant.posHistory) > 0 else [0,0]
         
                moveDist = math.hypot(ant.x - lastknownPos[0], ant.y - lastknownPos[1])
                # limited to 1 tile per move to prevent too much history
                if abs(moveDist) > 1:
                    ant.posHistory.append([ant.x, ant.y])
                    # Limit history size to prevent memory bloat
                    if len(ant.posHistory) > 200:
                        ant.posHistory = ant.posHistory[-100:]
           ## end history saving

            # Recording capture: full-life path for flagged ants, independent of
            # pathMode and never truncated (except the per-ant safety cap). Sample
            # only on meaningful movement (>=2 tiles) to keep the exported polyline
            # lean enough for a plotter.
            if ant.recorded:
                lp = ant.recordPath[-1]
                if (ant.x - lp[0]) ** 2 + (ant.y - lp[1]) ** 2 >= 4.0:
                    if len(ant.recordPath) < self.recordPointCap:
                        ant.recordPath.append([ant.x, ant.y])

            # Life decay - carrying ants get a flat discount to help them home.
            # Foragers (not carrying) walking on a food-pheromone trail burn
            # less life: trails pay in SURVIVAL (more steps to reach the food
            # the trail leads to), never in fitness, so they cannot be farmed
            # for score. This replaces the old trail_step fitness bonus, which
            # was 54-60% of all fitness awarded and rewarded loitering near
            # the hive where carriers' return paths converge.
            if ant.carryingFood:
                ant.life -= 0.25 #for now, just help ants get back to the hive
            else:
                foodPher = self.foodPheromoneGrid.GetVal(int(ant.x), int(ant.y))
                if foodPher and foodPher > 0:
                    # Strong trail = up to 80% reduction in life cost
                    reduction = min(0.8, foodPher / PHEROMONE_PEAK * 0.8)
                    ant.life -= (1 - reduction)
                else:
                    ant.life -= 1

            
            #check if the ant has a closestFood value, if so detect the distance and if close enough, consume the food
            
            antClosestFood = ant.ClossestFood
            if antClosestFood != [-1,-1]:
                distToFood = math.hypot(ant.x - antClosestFood[0], ant.y - antClosestFood[1])
                if distToFood < 1.5: #increased from 1 to handle ant at edge of cell
                    if ant.carryingFood == False: #if the ant is not carrying food force ants to return home to keep eating

                        # Use DecrementVal instead of RemoveVal to support food stacking
                        if self.foodGrid.DecrementVal(antClosestFood[0], antClosestFood[1]):
                        # print(f'consuming 1 food at {antClosestFood}')
                            # Remove from spatial index if food is now empty at this location
                            remaining_food = self.foodGrid.GetVal(antClosestFood[0], antClosestFood[1])
                            if remaining_food in (0, False):
                                self.foodSpatialIndex.remove(antClosestFood[0], antClosestFood[1])
                            
                            ant.ClossestFood = [-1,-1]
                            ant.FoodConsumed += 1
                            self.statPickups += 1
                            if ant.family is not None:
                                ant.family.pickups += 1
                            ant.life += 250  # Keep ant alive longer to return food
                            # Event: [step, "pickup", distance from nest in tiles]
                            ant.life_events.append([self.totalSteps, "pickup",
                                                    int(math.hypot(ant.x - self.hivePos[0],
                                                                   ant.y - self.hivePos[1]))])
                            ant.add_fitness(50, "pickup")
                            if ant.life > self.lifeCap:
                                ant.life = self.lifeCap

                            ant.carryingFood = True
                            # Record pickup position for navigation fitness
                            ant.foodPickupPos = [int(ant.x), int(ant.y)]
                            
                            # Track food eaten position for path mode visualization
                            if self.pathMode:
                                self.foodEatenPositions.append([int(ant.x), int(ant.y)])

                            # print(f'ant consumed food, food consumed: {ant.FoodConsumed}')
                            if ant.FoodConsumed > self.topFoodFound:
                                print(f'New top ant!!: {ant.FoodConsumed}')
                                self.topFoodFound = ant.FoodConsumed

                            # Per-epoch curriculum: grade the ant only on food
                            # gathered since the current world began
                            epoch_food = ant.FoodConsumed - ant.epochFoodBase
                            if epoch_food > self.epochTopFood:
                                self.epochTopFood = epoch_food
                                # Announce each curriculum walk-out step
                                d = self.effectiveMinFoodDist()
                                if d != self._curriculumDistShown:
                                    self._curriculumDistShown = d
                                    print(f'[CURRICULUM] Epoch top {epoch_food} food - '
                                          f'min food distance walks out to {d} tiles '
                                          f'(full difficulty at {self.minFoodHiveDist})')
                            
            # if self.foodGrid.GetVal(int(ant.x), int(ant.y)) == 1: #ANT ON FOOD
            #     ant.energy += 10
            #     ant.FoodConsumed += 1
            #     ant.life += 30 #reward the ant for finding food
            #     # print(f'ant consumed food, food consumed: {ant.FoodConsumed}')
            #     if ant.FoodConsumed > topFoodCount:
            #         print(f'New top ant!!: {ant.FoodConsumed}')
            #     # self.foodGrid.SetVal(int(ant.x), int(ant.y), 0)
            #     self.foodGrid.RemoveVal(int(ant.x), int(ant.y))
            # Actions when ant moves to a new cell: terrain cost, digging, pheromones
            x_pos = int(ant.x)
            y_pos = int(ant.y)
            
            # Check if ant has moved to a new cell
            if ant.prevCellX != x_pos or ant.prevCellY != y_pos:
                
                # === TERRAIN ENERGY COST AND DIGGING ===
                terrain_density = self.terrainGrid.GetVal(x_pos, y_pos)
                if terrain_density in ([], None, False):
                    terrain_density = 0
                
                if terrain_density > 0:
                    # Apply energy cost: base(1) + density/2
                    # Note: base cost of 1 is already applied via ant.life -= 1 elsewhere
                    ant.life -= (terrain_density / self.maxTerrainDensity
                                 * self.terrainMaxLifeCost)
                    
                    # Dig: reduce terrain density by 0.5
                    new_density = terrain_density - 0.5
                    if new_density <= 0:
                        self.terrainGrid.RemoveVal(x_pos, y_pos)
                    else:
                        self.terrainGrid.SetVal(x_pos, y_pos, new_density)
                
                # === PHEROMONE DROPPING ===
                # MAX RULE: a cell keeps the strongest deposit made on it
                # instead of summing them. Summing made concentration track
                # TRAFFIC, so the strongest food scent sat at the nest (where
                # every return path converges) and "uphill" led foragers home.
                # With the max rule the field is a clean distance-to-source
                # map; evaporation (decayAll) still erases unused trails.
                # Deposit strength falls with actual DISTANCE from the source
                # (hive for nest pheromone, pickup site for food pheromone),
                # scaled to the world via pheromoneDepositRange. This forms a
                # true spatial gradient pointing back to the source and spans
                # the whole map regardless of size. (An earlier version
                # decayed by STEPS since the source, which both failed to
                # scale with world size and let a wandering ant exhaust its
                # budget before ever reaching distant food - so far trails
                # never formed.)
                rng = self.pheromoneDepositRange
                if ant.carryingFood:
                    # Carrier drops food pheromone, strongest at the food
                    # (gradient points other foragers toward the food).
                    if ant.foodPickupPos is not None:
                        dist = math.hypot(x_pos - ant.foodPickupPos[0],
                                          y_pos - ant.foodPickupPos[1])
                    else:
                        dist = 0
                    amount = PHEROMONE_PEAK * (1.0 - dist / rng)
                    if amount > 0:
                        getCurrentPher = self.foodPheromoneGrid.GetVal(x_pos, y_pos)
                        if getCurrentPher in (0, False, None):
                            getCurrentPher = 0
                        if amount > getCurrentPher:
                            self.foodPheromoneGrid.SetVal(x_pos, y_pos, amount)
                else:
                    # Forager drops nest pheromone, strongest at the hive
                    # (gradient guides carriers home).
                    dist = math.hypot(x_pos - self.hivePos[0], y_pos - self.hivePos[1])
                    amount = PHEROMONE_PEAK * (1.0 - dist / rng)
                    if amount > 0:
                        getCurrentPher = self.nestPheromoneGrid.GetVal(x_pos, y_pos)
                        if getCurrentPher in (0, False, None):
                            getCurrentPher = 0
                        if amount > getCurrentPher:
                            self.nestPheromoneGrid.SetVal(x_pos, y_pos, amount)
                
                # Update previous cell position
                ant.prevCellX = x_pos
                ant.prevCellY = y_pos
                
            # #check if front pos has pheromones (both types)
            # nestPherVal = self.nestPheromoneGrid.GetVal(int(frontPos[0]), int(frontPos[1]))
            # foodPherVal = self.foodPheromoneGrid.GetVal(int(frontPos[0]), int(frontPos[1]))
            
            # # Update ant's pheromone sensors
            # if nestPherVal != [] and nestPherVal != None and nestPherVal > 0:
            #     ant.nestPherFront = nestPherVal
            # else:
            #     ant.nestPherFront = 0
                
            # if foodPherVal != [] and foodPherVal != None and foodPherVal > 0:
            #     ant.foodPherFront = foodPherVal
            # else:
            #     ant.foodPherFront = 0
                

                
            
            # for food in self.food:
            #     if ant.x == food[0] and ant.y == food[1]:
            #         ant.energy += 10
            #         self.food.remove(food)
            # for wall in self.walls:
            #     if ant.x == wall[0] and ant.y == wall[1]:
            #         ant.energy -= 10

        # print('ants updated')
        
        # Remove dead ants using list comprehension (O(n) instead of O(n²))
        # First, separate living and dead ants in a single pass
        living_ants = []
        dead_ants = []
        for ant in self.ants:
            if ant.life <= 0:
                dead_ants.append(ant)
            else:
                living_ants.append(ant)
        
        # Replace ants list with living ants only
        self.ants = living_ants
        
        # Process dead ants
        for ant in dead_ants:
            # Recording: a flagged ant just finished its full life - bank its path.
            if ant.recorded:
                self._finalizeRecordPath(ant, alive_after=False)

            # If debugbrain ant died, auto-select new ant if debug mode is enabled
            if ant.DebugBrain:
                if self.brainDebugEnabled:
                    self.selectNewDebugAnt()
            
            # === DEATH FITNESS CALCULATION ===
            
            # If ant died while carrying food, give partial credit for progress
            if ant.carryingFood and ant.foodPickupPos is not None:
                nav_fitness = ant.calculateNavigationFitness()
                ant.add_fitness(nav_fitness, "death_nav")  # Can be positive or negative (capped)
            
            foodConsumed = ant.FoodConsumed  # This is actually "completed trips"
            antFitness = ant.fitness

            # Exploration bonus: reward ants that ventured far (capped WELL
            # below a single pickup (50) and delivery (500+), so foraging
            # always dominates). Awarded to EVERY ant, not just deliverers -
            # in a cold start 99.9% of ants die with zero fitness otherwise,
            # leaving selection nothing to work on. This gives the bottom of
            # the population a gradient: farther explorers out-breed loiterers
            # until real foragers appear and take over the board.
            exploration_bonus = min(30, int(ant.FarthestTraveled * 0.3))
            if exploration_bonus > 0:
                antFitness += exploration_bonus
                # Record on the ant's breakdown too so the death log captures it.
                ant.fitness_sources["death_exploration"] = (
                    ant.fitness_sources.get("death_exploration", 0) + exploration_bonus
                )

            # Brain color & event list captured once for both the on-disk log
            # and the in-memory lifeline view.
            try:
                _color = ant.Color
                ant_color = [int(_color[0]), int(_color[1]), int(_color[2])]
            except Exception:
                ant_color = [200, 200, 200]
            birth_step = getattr(ant, "birthStep", 0)
            life_events = list(getattr(ant, "life_events", []))
            lifespan = self.totalSteps - birth_step

            # In-memory record consumed by drawLifeLines (L key)
            self.deathLifeRecords.append({
                "antID": list(ant.antID),
                "color": ant_color,
                "birth_step": birth_step,
                "death_step": self.totalSteps,
                "lifespan": lifespan,
                "events": life_events,
                "fitness_final": antFitness,
                "food_consumed": foodConsumed,
            })
            if len(self.deathLifeRecords) > self.deathLifeMax:
                # Drop oldest in chunks to amortize cost
                drop = len(self.deathLifeRecords) - self.deathLifeMax
                del self.deathLifeRecords[:drop]

            # Per-death log line for post-hoc analysis
            if self.deathLogFile is not None:
                try:
                    death_entry = {
                        "step": self.totalSteps,
                        "antID": list(ant.antID),
                        "food_consumed": foodConsumed,
                        "lifespan": lifespan,
                        "fitness_final": antFitness,
                        "fitness_breakdown": dict(ant.fitness_sources),
                        "brain_size": len(ant.brain),
                        "brain_hash": hash(tuple(tuple(g) for g in ant.brain)) & 0xFFFFFFFF,
                        "farthest": int(ant.FarthestTraveled),
                        "carrying_at_death": bool(ant.carryingFood),
                        "color": ant_color,
                        "birth_step": birth_step,
                        "events": life_events,
                    }
                    self.deathLogFile.write(json.dumps(death_entry) + '\n')
                    self._deathsSinceFlush += 1
                    if self._deathsSinceFlush >= 500:
                        self.deathLogFile.flush()
                        self._deathsSinceFlush = 0
                except Exception:
                    pass
            
            antBrain = ant.brain
            self.totalDeadAnts += 1
            # === LEADERBOARD UPDATE: max-retention ===
            # An entry keeps the best fitness any of its lives ever achieved.
            # Lucky exploratory runs matter here: success is rare even for
            # good brains, so averaging in failed clone lives suppressed the
            # very lineages that delivered before cloning could amplify them.
            # (An averaging variant was tried 2026-06-11 and reverted.)
            #
            # Admission: any positive fitness qualifies (exploration counts),
            # not just completed trips - during a cold start the board fills
            # with the best explorers so the breeding pool has a gradient to
            # climb; real foragers (500+ per delivery) displace them the
            # moment they exist. Cheap pre-check keeps the O(board) brain
            # dedup scan away from the flood of below-minimum deaths.
            board_min = (self.BestAnts[-1]["fitness"]
                         if len(self.BestAnts) >= MAX_LEADERBOARD_SIZE else 0)
            if self.families is None and antFitness > 0 and (len(self.BestAnts) < MAX_LEADERBOARD_SIZE
                                   or antFitness > board_min):
                # Check if this brain already exists in BestAnts
                brain_key = tuple(tuple(gene) for gene in antBrain)
                existing_idx = None
                for idx, existing_ant in enumerate(self.BestAnts):
                    if brain_key == tuple(tuple(gene) for gene in existing_ant["brain"]):
                        existing_idx = idx
                        break

                # For clones, also check if parent exists on leaderboard by antID
                parent_idx = None
                if existing_idx is None and ant.antID[1] == "CL" and ant.antID[2] != -1:
                    parent_id = ant.antID[2]
                    for idx, existing_ant in enumerate(self.BestAnts):
                        if existing_ant["antID"][0] == parent_id:
                            parent_idx = idx
                            break

                if existing_idx is not None:
                    # Brain already exists - only update fitness if this one scored higher
                    if antFitness > self.BestAnts[existing_idx]["fitness"]:
                        self.BestAnts[existing_idx]["fitness"] = antFitness
                        self.BestAnts[existing_idx]["food"] = foodConsumed
                    # If this was a live-champion entry, its owner just died -
                    # it's a normal (final) entry from here on
                    self.BestAnts[existing_idx].pop("live", None)
                elif parent_idx is not None:
                    # Clone's parent exists - elevate parent's fitness if clone did better
                    if antFitness > self.BestAnts[parent_idx]["fitness"]:
                        self.BestAnts[parent_idx]["fitness"] = antFitness
                        self.BestAnts[parent_idx]["food"] = foodConsumed
                else:
                    # New brain and no parent on board - add it
                    self.BestAnts.append({"food": foodConsumed, "brain": antBrain,
                                          "antID": ant.antID, "fitness": antFitness})

                # Update top fitness for tracking purposes (not stagnation)
                if antFitness > self.lastTopFitness:
                    self.lastTopFitness = antFitness

        # === LIVE CHAMPION UPSERT ===
        # Good ants live long (pickups/deliveries refill life), which used to
        # lock their genes out of the breeding pool until they died - and let
        # the stagnation clock run out underneath a thriving champion. Every
        # 500 steps, living ants that have delivered and would make the board
        # are upserted so descendants can start spawning immediately. When the
        # ant later dies, the death path above finds the same brain key and
        # finalizes the entry (death fitness includes the nav/exploration
        # bonuses, so update-if-higher does the right thing).
        if (self.monoBrain is None and self.families is None
                and self.totalSteps % 500 == 0 and self.ants):
            board = self.BestAnts
            board_full = len(board) >= MAX_LEADERBOARD_SIZE
            board_min = min(e["fitness"] for e in board) if board_full else 0
            by_brain = {tuple(tuple(g) for g in e["brain"]): e for e in board}
            live_activity = False
            for ant in self.ants:
                if ant.fitness_sources.get("deliver_base", 0) <= 0:
                    continue  # must have completed at least one delivery
                if board_full and ant.fitness <= board_min:
                    continue  # wouldn't make the board
                key = tuple(tuple(g) for g in ant.brain)
                entry = by_brain.get(key)
                if entry is not None:
                    # Already on the board (live or ancestral) - refresh upward
                    if ant.fitness > entry["fitness"]:
                        entry["fitness"] = ant.fitness
                        entry["food"] = ant.FoodConsumed
                        live_activity = True
                else:
                    new_entry = {"food": ant.FoodConsumed, "brain": ant.brain,
                                 "antID": ant.antID, "fitness": ant.fitness,
                                 "live": True}
                    board.append(new_entry)
                    by_brain[key] = new_entry
                    live_activity = True
                    print(f'[LIVE CHAMPION] Ant {ant.antID[0]} joined the leaderboard while alive '
                          f'(fitness {int(ant.fitness)}, food {ant.FoodConsumed})')
            if live_activity:
                # A living ant still gaining fitness IS progress - don't let
                # stagnation cull/reset a world with a thriving champion in it.
                self.lastLeaderboardChangeStep = self.totalSteps

        #remove old pheromone cells and decay both types
        # Batch pheromone decay every 5 frames for performance.
        # 0.02/5steps = 0.004/step. Evaporation must stay brisk: food depletes
        # at a cluster and replenishes elsewhere, so a trail to a now-empty
        # spot has to fade fast or foragers (which get a life discount for
        # following food pheromone) lock onto dead trails and stop exploring.
        # Halving this to 0.002 caused exactly that - a monotonic foraging
        # collapse with no recovery. The trail-REACH problem the deposit
        # rework targeted is solved by distance-based deposits, not by
        # slowing evaporation.
        if self.totalSteps % 5 == 0:
            decay_rate = 0.02

            # Vectorized decay for both pheromone grids (much faster than per-cell iteration)
            self.nestPheromoneGrid.decayAll(decay_rate)
            self.foodPheromoneGrid.decayAll(decay_rate)

        # print('pheromone updated')
        
        # Only replenish food when it drops below 50% of max
        currentFood = self.foodGrid.sumValues()
        if currentFood < self.maxFood * 0.5:
            quadrant = int(self.totalSteps / 200) % 4
            # Scale food replenishment amounts based on field size
            baseSmall = max(1, int(100 * self.fieldScaleFactor))
            baseLarge = max(10, int(800 * self.fieldScaleFactor))
            baseCluster = max(1, int(25 * self.fieldScaleFactor))
            
            # Add more food clusters in all quadrants for better distribution
            self.ReplenishFood((quadrant+1)% 4, baseSmall)
            self.ReplenishFood((quadrant+2)% 4, baseSmall)
            self.ReplenishFood((quadrant+3)% 4, baseSmall)
            self.ReplenishFood(quadrant, baseLarge)
            
            # Add additional smaller clusters in all quadrants every step
            for q in range(4):
                self.ReplenishFood(q, baseCluster)
            # print('food replenished')

        # Curriculum supply guarantee: keep a reachable cluster near the nest
        # ONLY during the bootstrap (before any ant has gathered
        # bootstrapFoodTarget food this epoch). Once the colony forages at all,
        # placement is pure random drops and the ladder only sets the minimum
        # distance. History: always-on bred a nest-welfare loop (top food froze,
        # brains shrank); gating at full difficulty still trapped run ea9c318d
        # for 620k steps - with drops on every rung, no single ant ever
        # reached the 13-food graduation mark, so the drops never stopped. If
        # the colony collapses, the thermostat walks epochTopFood back below
        # the target and the guarantee re-engages for the re-bootstrap only.
        if (self.curriculumEnabled and self.totalSteps % 200 == 0
                and self.epochTopFood < self.bootstrapFoodTarget):
            self._ensureNearFood()

        # Curriculum thermostat: if nobody has delivered for 3000+ steps, step
        # the ladder back down (one rung per 1500 steps of continued silence),
        # so a collapsed economy always gets a reachable on-ramp back.
        if (self.curriculumEnabled and self.epochTopFood > 0 and self.totalSteps % 500 == 0
                and self.totalSteps - self.lastDeliveryStep > 3000
                and self.totalSteps - self._lastCurriculumDecay > 1500):
            self.epochTopFood -= 1
            self._lastCurriculumDecay = self.totalSteps
            d = self.effectiveMinFoodDist()
            if d != self._curriculumDistShown:
                self._curriculumDistShown = d
                print(f'[CURRICULUM] No deliveries for 3000+ steps - ladder steps back '
                      f'to {d} tiles (epoch top now {self.epochTopFood})')

        repop_result = self.Repopulate()
        if self.families is not None:
            self.families.step()
        endTime = time.time()
        self.UpdateTime = endTime - startTime
        
        # Check for stagnation and apply evolution adjusters if needed
        # (skipped entirely in monoculture test mode - no evolution).
        steps_since_improvement = self.totalSteps - self.lastLeaderboardChangeStep
        if (self.monoBrain is None and self.families is None
                and steps_since_improvement >= self.stagnationThreshold):
            self.ApplyEvolutionAdjusters()
        
        # Check for world reset interval
        if self.worldResetInterval > 0:
            steps_since_reset = self.totalSteps - self.lastWorldReset
            if steps_since_reset >= self.worldResetInterval:
                self.reset_world(reason="interval")

        # Reset the world if more than half of the initial walls have eroded away.
        # Checked every 500 steps so the scan cost is negligible.
        if self.totalSteps % 500 == 0 and self.initialWallCount > 0:
            current_walls = self._countWalls()
            if current_walls < self.initialWallCount * 0.5:
                print(f"[WALL EROSION] Walls dropped to {current_walls}/{self.initialWallCount} (<50%) - resetting world")
                self.reset_world(reason="wall_erosion")

        # Reset the world once the ants have dug away enough of the dirt
        # (remaining diggable soil below dirtResetRemainingFrac of the start:
        # 6% on desktop, 60% on Pi). Same 500-step cadence, cheap scan.
        # Must be its own `if`: as an `elif` of the wall check it never ran,
        # because every world has walls.
        if self.totalSteps % 500 == 0 and self.initialDirt > 0:
            current_dirt = self._sumDirt()
            if current_dirt < self.initialDirt * self.dirtResetRemainingFrac:
                pct_gone = 100 * (1 - current_dirt / self.initialDirt)
                print(f"[DIRT EROSION] {pct_gone:.0f}% of dirt dug away "
                      f"(<{100*self.dirtResetRemainingFrac:.0f}% remains) - resetting world")
                self.reset_world(reason="dirt_erosion")

        if self.totalSteps % 1000 == 0:
            print("------------------report-----------------")
            print(f'Steps So Far: {self.totalSteps}')
            print(f'Total Ants: {len(self.ants)}')
            print(f'Total Dead Ants: {self.totalDeadAnts}')
            print(f'Top Food Found: {self.topFoodFound}')
            print(f'Best Fitness: {self.lastTopFitness}')
            print(f'Steps Since Leaderboard Change: {steps_since_improvement}/{self.stagnationThreshold}')
            print(f'Current Leaderboard Size: {len(self.BestAnts)}')
            if len(self.BestAnts) >= MAX_LEADERBOARD_SIZE:
                print(f'Lowest Leaderboard Fitness: {self.lastLowestLeaderboardFitness}')
            if self.worldResetInterval > 0:
                steps_until_reset = self.worldResetInterval - (self.totalSteps - self.lastWorldReset)
                print(f'Steps Until World Reset: {steps_until_reset}/{self.worldResetInterval}')
            print(f'Update Time: {self.UpdateTime}')
            if "probbest" in repop_result:
                print(f'Repopulate Probiability of best ant: {repop_result["probbest"]}')
            print("----------------------------------------")
            #randomize the hive pos
            # self.hivePos = [random.randint(0, self.width), random.randint(0, self.height)]

        # Generate diagnostic report periodically
        if REPORT_INTERVAL > 0 and self.totalSteps - self.lastReportStep >= REPORT_INTERVAL:
            self.generateReport()

        # if self.totalSteps % 10000 == 0:
            # self.hivePos = [random.randint(0, self.width), random.randint(0, self.height)]

        # print('update done')


    def LoadSingleBrain(self, quantity, filepath, rank=0):
        """Monoculture test: seed the ENTIRE colony with ONE brain and keep it
        pure (no evolution). Picks the rank-th best brain (0 = highest fitness)
        from a best-ants JSON file, clones it to every ant, and sets monoBrain so
        Repopulate keeps respawning that same brain and stagnation is skipped."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
        except (IOError, json.JSONDecodeError) as e:
            print(f"[MONO] Could not read {filepath}: {e}")
            return
        ants = data.get("BestAnts", data) if isinstance(data, dict) else data
        ants = [a for a in ants if isinstance(a, dict) and a.get("brain")]
        ants.sort(key=lambda a: a.get("fitness", a.get("food", 0) * 10), reverse=True)
        if not ants:
            print(f"[MONO] No usable brains in {filepath}")
            return
        rank = max(0, min(rank, len(ants) - 1))
        chosen = ants[rank]

        # Normalize synapses to the current 6-element format (cache tanh).
        norm = []
        for syn in chosen["brain"]:
            if len(syn) == 5:
                norm.append([syn[0], syn[1], syn[2], syn[3], syn[4], synapse_weight(syn[3])])
            else:
                norm.append(list(syn))
        self.monoBrain = norm
        self.loadMode = False  # not the mixed best-ants load path

        print(f"[MONO] Single-brain test: rank {rank} of {len(ants)} "
              f"(fitness {chosen.get('fitness', '?')}, food {chosen.get('food', '?')}, "
              f"{len(norm)} synapses) from {os.path.basename(filepath)}")
        # Drop the random ants create_world() seeded at construction - the colony
        # must be nothing but clones of the test brain.
        self.ants = []
        for _ in range(int(quantity)):
            a = self.add_ant(brain=[list(s) for s in norm], startP=self.hivePos)
            a.antID[1] = "L"
        print(f"[MONO] Spawned {len(self.ants)} identical clones. "
              f"Evolution is OFF - pure monoculture.")

    def LoadBestAnts(self, quantity, max_files=25):
        """load the best ants from a random selection of files
        
        Args:
            quantity: Number of ants to load
            max_files: Maximum number of JSON files to randomly select (default 5)
        """
        print("Loading Best Ants")
        bestAntsFound = []
        
        searchFolder = 'dataSave/best'
        
        # First, collect all valid JSON file paths
        all_json_files = []
        for root, dirs, files in os.walk(searchFolder):
            for file in files:
                # Skip history files - they have a different format
                if file.endswith('_history.json'):
                    continue
                if file.endswith('.json'):
                    all_json_files.append(f'{searchFolder}/{file}')
        
        # Randomly select a handful of files
        if len(all_json_files) > max_files:
            selected_files = random.sample(all_json_files, max_files)
            print(f'Randomly selected {max_files} of {len(all_json_files)} available files')
        else:
            selected_files = all_json_files
            print(f'Loading all {len(selected_files)} available files')
        
        # Load only the selected files
        for filepath in selected_files:
            with open(filepath, 'r') as f:
                filename = os.path.basename(filepath)
                print(f'Loading: {filename}')
                data = f.read()
                data = json.loads(data)
                bestAnts = data["BestAnts"]
                bestAntsFound.extend(bestAnts)
        # Handle missing fitness keys in old data files
        for ant in bestAntsFound:
            if "fitness" not in ant:
                # Calculate fitness from food for old data files
                ant["fitness"] = ant["food"] * 10  # Basic conversion from food to fitness
        
        #sort the best ants
        # bestAntsFound = sorted(bestAntsFound, key=lambda x: x["food"], reverse=True)
        bestAntsFound = sorted(bestAntsFound, key=lambda x: x.get("fitness", x["food"] * 10), reverse=True)
        #filter and make sure unique ant brains only
        # bestAntsFound = [dict(t) for t in {tuple(d.items()) for d in bestAntsFound}]
        brainList = []
        freshAnts = []
        for ant in bestAntsFound:
            if ant["brain"] not in brainList:
                brainList.append(ant["brain"])
                freshAnts.append(ant)
        bestAntsFound = freshAnts

        # Keep only the top performers as the seed pool
        bestAntsFound = bestAntsFound[:500]
        print(f'Found {len(bestAntsFound)} unique best ants from files (top 500 kept)')
        if bestAntsFound:
            print(f"Best Ant Range: {bestAntsFound[0].get('fitness', 'N/A')} - {bestAntsFound[-1].get('fitness', 'N/A')}")

        # Cache loaded ant brains for reuse during repopulation.
        # Accept both synapse formats: legacy 5-element and current 6-element
        # (with cached tanh). Normalize legacy synapses to 6 elements.
        valid_loaded_brains = []
        for ant in bestAntsFound:
            antBrain = ant.get("brain", [])
            if isinstance(antBrain, list) and len(antBrain) > 0:
                if isinstance(antBrain[0], list) and len(antBrain[0]) in (5, 6):
                    norm = []
                    for syn in antBrain:
                        if len(syn) == 5:
                            norm.append([syn[0], syn[1], syn[2], syn[3], syn[4], synapse_weight(syn[3])])
                        else:
                            norm.append(syn)
                    valid_loaded_brains.append(norm)
        self.loadedAntBrains = valid_loaded_brains
        self.loadMode = True

        loadedAnts = 0
        for i in range(int(quantity)):
            if self._spawn_loaded_ant():
                loadedAnts += 1
        print(f'Loaded {loadedAnts} best ants from file')

    def _spawn_loaded_ant(self):
        if not self.loadedAntBrains:
            return False
        randomPick = random.randint(0, len(self.loadedAntBrains) - 1)
        antBrain = self.loadedAntBrains[randomPick].copy()
        if not antBrain or not isinstance(antBrain[0], list) or len(antBrain[0]) not in (5, 6):
            return False
        new_ant = self.add_ant(brain=antBrain, startP=self.hivePos)
        new_ant.antID[1] = 'L' #loaded ant
        return True


    def drawPaths(self, screen, isPi=False):
        # fill screen with .9 alpha so history fades away
        # screen.setAlpha(10)
        # screen.fill((25, 25, 25, 50), special_flags=pygame.BLEND_RGBA_MULT)
        
        # print("Drawing Paths")

        fade = pygame.Surface((self.screenSize[0], self.screenSize[1]))
        fade.fill((25, 25, 25))
        # Lower alpha = slower fade = trails linger longer. Every living ant's
        # path is redrawn each frame (both Pi and desktop), so a moderate fade
        # keeps trails visible without letting them pile up into a bright smear.
        fade.set_alpha(5)
        screen.blit(fade, (0, 0))

        # Trails are just each ant's walked movement history - draw every ant
        # that has moved, plainly at full brain color. No opacity/dimming: the
        # carrying-vs-foraging idea belongs to the pheromone grids, not the
        # walked-path trails.
        for ant in self.ants:
            if len(ant.posHistory) > 1:
                points = [self.WorldToScreen(pos) for pos in ant.posHistory]
                pygame.draw.lines(screen, ant.Color, False, points, 1)
        
        # Draw active food as single dark-green pixels (one per cell, ignoring stack count)
        for fx, fy in self.foodGrid.active_cells:
            sx, sy = self.WorldToScreen([fx, fy])
            pygame.draw.rect(screen, (0, 100, 0), (int(sx), int(sy), 1, 1))

        # Draw white '+' markers where food was eaten (draw once, then clear so they fade)
        for pos in self.foodEatenPositions:
            screen_pos = self.WorldToScreen(pos)
            px, py = int(screen_pos[0]), int(screen_pos[1])
            # Draw small '+' shape (5 pixels each direction)
            pygame.draw.line(screen, (255, 255, 255), (px - 3, py), (px + 3, py), 1)
            pygame.draw.line(screen, (255, 255, 255), (px, py - 3), (px, py + 3), 1)
        self.foodEatenPositions.clear()  # Clear after drawing so they fade out naturally
                        
        timeDelta = time.time() - self.LastSave
        timeDistance = 60 #save every minute
      


        if timeDelta > timeDistance:
            #save the best ants to a file
            self.saveData()
            #also save an image of the screen (only if not Pi Mode)
            if isPi == False:
                # PNG saving disabled for performance
                # tCode = time.strftime("%Y%m%d-%H%M%S")
                # pygame.image.save(screen, f'dataSave/{tCode}.png')
                pass
            
            self.LastSave = time.time()



    def drawAnts(self,screen, isPi=False):
        screen.fill((25,25,25))
        #preload the best ants from a file
        #find all files

        
        #update 10 times
        #for i in range(2):
        # self.update()

        # Cache active pheromone lists (avoid calling listActive() 4x per frame)
        activeNestPhers = self.nestPheromoneGrid.listActive()
        activeFoodPhers = self.foodPheromoneGrid.listActive()
        
        # Find maximum pheromone values for both types for proper scaling
        maxNestPher = 0
        maxFoodPher = 0
        
        for pher in activeNestPhers:
            pherVal = pher[2]
            if pherVal > maxNestPher:
                maxNestPher = pherVal
                
        for pher in activeFoodPhers:
            pherVal = pher[2]
            if pherVal > maxFoodPher:
                maxFoodPher = pherVal
            
        self.TopPheromone = max(maxNestPher, maxFoodPher)
        
        # Draw nest pheromones (blue - paths to nest)
        for pher in activeNestPhers:
            pherVal = pher[2]
            if pherVal <= 0.2:  # Skip barely-visible pheromones
                continue
            ppxy = self.WorldToScreen([pher[0], pher[1]])
            
            if maxNestPher > 0:
                colorVal = pherVal / maxNestPher * 255.0
                if colorVal < 10:
                    colorVal = 10
                
                ppxy = (int(ppxy[0]), int(ppxy[1]))
                pygame.draw.rect(screen, (0, 0, colorVal), ((ppxy[0]), (ppxy[1]), int(self.TileSize), int(self.TileSize)))
        
        # Draw food pheromones (red - paths to food)
        for pher in activeFoodPhers:
            pherVal = pher[2]
            if pherVal <= 0.2:  # Skip barely-visible pheromones
                continue
            ppxy = self.WorldToScreen([pher[0], pher[1]])
            
            if maxFoodPher > 0:
                colorVal = pherVal / maxFoodPher * 255.0
                if colorVal < 10:
                    colorVal = 10
                
                ppxy = (int(ppxy[0]), int(ppxy[1]))
                pygame.draw.rect(screen, (colorVal, 0, 0), ((ppxy[0]), (ppxy[1]), int(self.TileSize), int(self.TileSize)))
        timeDelta = time.time() - self.LastSave
        timeDistance = 60 #save every minute
        if isPi:
            timeDistance = 60*60 # hour #save every hour for the pi

        if timeDelta > timeDistance:
            #save the best ants to a file
            self.saveData()
            #also save an image of the screen (only if not Pi Mode)
            if isPi == False:
                # PNG saving disabled for performance
                # tCode = time.strftime("%Y%m%d-%H%M%S")
                # pygame.image.save(screen, f'dataSave/{tCode}.png')
                pass
            self.LastSave = time.time()

        # Draw terrain - simple cyberpunk style (cool gray + cyan accent).
        # The terrain layer is CACHED: it only changes slowly (ant digging), so
        # it is redrawn to an offscreen surface at most every 30 draws and
        # blitted each frame. This cuts ~1000 rect calls per frame on a mostly-
        # dirt field, which was a measurable share of Pi render time.
        self._terrainSurfAge += 1
        needRebuild = (self._terrainSurf is None
                       or self._terrainSurfAge >= 30
                       or self._terrainSurf.get_size() != screen.get_size())
        if needRebuild:
            self._terrainSurfAge = 0
            tsurf = self._terrainSurf
            if tsurf is None or tsurf.get_size() != screen.get_size():
                tsurf = pygame.Surface(screen.get_size())
                tsurf.set_colorkey((0, 0, 0))  # black = transparent (terrain colors are never pure black)
                self._terrainSurf = tsurf
            tsurf.fill((0, 0, 0))
            ts = int(self.TileSize)
            tgrid = self.terrainGrid.grid
            wall = self.WALL_DENSITY
            maxTD = self.maxTerrainDensity
            for (gx, gy) in self.terrainGrid.active_cells:
                density = tgrid[gx][gy]
                tpxy = self.WorldToScreen([gx, gy])
                tx, ty = int(tpxy[0]), int(tpxy[1])

                # Draw impassable walls in a cold grey color
                if density == wall:
                    # Dark cold grey base
                    pygame.draw.rect(tsurf, (40, 80, 88), (tx, ty, ts, ts))
                    # Lighter cold grey border with blue tint
                    pygame.draw.rect(tsurf, (100, 110, 125), (tx, ty, ts, ts), 1)
                    continue

                if density <= 0:
                    continue

                norm_density = min(density / maxTD, 1.0)

                # Cool gray fill - darker = denser
                gray = int(30 + (1 - norm_density) * 40)
                cyan_tint = int(norm_density * 60)
                terrain_color = (gray, gray + cyan_tint // 3, gray + cyan_tint // 2)
                pygame.draw.rect(tsurf, terrain_color, (tx, ty, ts, ts))

                # Single cyan dot for high density blocks only
                if norm_density > 0.6:
                    cx, cy = tx + ts // 2, ty + ts // 2
                    dot_brightness = int(80 + norm_density * 100)
                    tsurf.set_at((cx, cy), (0, dot_brightness, dot_brightness + 20))
        screen.blit(self._terrainSurf, (0, 0))

        # Draw food on top of terrain
        for food in self.foodGrid.listActive():
            food_count = food[2]
            if food_count == 0:
                continue
            fpxy = self.WorldToScreen(food)
            fpxy = (int(fpxy[0]), int(fpxy[1]))
            
            # Calculate visual intensity based on food stack count
            # Cap at 10 for visual purposes to prevent overly bright colors
            visual_count = min(food_count, 10)
            
            # Base green color that gets brighter with more food
            base_green = 100
            intensity_green = base_green + (visual_count * 15)  # Gets brighter with more food
            intensity_green = min(intensity_green, 255)
            
            cx = fpxy[0] + self.TileSize/2
            cy = fpxy[1] + self.TileSize/2
            
            # Draw multiple concentric circles to show "stacking" effect
            if food_count == 1:
                # Single food - simple circle
                pygame.draw.circle(screen, (0, intensity_green, 0), (int(cx), int(cy)), int(self.TileSize/2), 1)
            else:
                # Multiple food - show stacking with filled circle and rings
                # Fill the center for stacked food
                pygame.draw.circle(screen, (0, intensity_green//2, 0), (int(cx), int(cy)), int(self.TileSize/3))
                
                # Draw concentric rings to show stacking depth
                for ring in range(min(3, visual_count)):  # Max 3 rings for visual clarity
                    ring_radius = int(self.TileSize/2) - ring * 2
                    if ring_radius > 0:
                        ring_intensity = intensity_green - (ring * 30)
                        ring_intensity = max(ring_intensity, 50)  # Keep minimum visibility
                        pygame.draw.circle(screen, (0, ring_intensity, 0), (int(cx), int(cy)), ring_radius, 1)
                
                # Add a small text indicator for high food counts (only if not Pi mode)
                if food_count > 5 and not isPi:
                    font = self._get_font(12)
                    text = font.render(str(food_count), True, (255, 255, 255))
                    text_rect = text.get_rect(center=(int(cx), int(cy)))
                    screen.blit(text, text_rect)
            

        for ant in self.ants:
            pxy = self.WorldToScreen((ant.x, ant.y))
            pxy = (int(pxy[0]), int(pxy[1]))
            #square if the ant is blocked
            
            RV = ant.Color[0]
            GV = ant.Color[1]
            BV = ant.Color[2]
                            
            #if ant.blockedFront:
            # pygame.draw.rect(screen, (RV,GV,BV), (pxy[0]-.5, pxy[1]-.5, 1, 1))
            #a single pixel is like this : surface.set_at((x, y), color)
            screen.set_at((pxy[0], pxy[1]), (RV,GV,BV))

            #if ant has food, make a box around ant
            if ant.carryingFood:
                pygame.draw.rect(screen, (RV,GV,BV), (pxy[0]-2, pxy[1]-2, 5, 5), 1)

            #pos
            # print(f'ant pos: {pxy}')
            # else:
                # pygame.draw.circle(screen, (RV,GV,BV), (int(pxy[0]), int(pxy[1])), 2.5)
                
            #draw the path of the ant
            # print(ant.posHistory)
          
          

            #draw the direction of the ant with a line
            # pygame.draw.line(screen, (0, 0, 0), (pxy[0], pxy[1]), (pxy[0] + math.cos(ant.direction) * 10, pxy[1] + math.sin(ant.direction) * 10))



            #debug show a line to the closest food
            # if ant.ClossestFood != [-1,-1]:
            #     fpxy = self.WorldToScreen(ant.ClossestFood)
            #     pygame.draw.line(screen, (0, 255, 0), (pxy[0], pxy[1]), (fpxy[0], fpxy[1]))
            if ant.DebugBrain:
                
                #draw a hollow around the ant 20 pixels
                # Note: removed delay to prevent FPS drop
                
                pygame.draw.circle(screen, (RV,GV,BV), (int(pxy[0]), int(pxy[1])) , 20, width=1)
                
                #draw the direction of the ant with a line
                pygame.draw.line(screen, (0, 0, 0), (pxy[0], pxy[1]), (pxy[0] + math.cos(ant.direction) * 20, pxy[1] + math.sin(ant.direction) * 20 ))
                
                #show the ant info next to the ant
                #direction
                font = self._get_font(20)
                text = font.render(f'DIR:{ant.direction}', True, (255,255,255))
                screen.blit(text, (pxy[0]+10, pxy[1]))
                #life
                text = font.render(f'LIFE:{ant.life}', True, (255,255,255))
                screen.blit(text, (pxy[0]+10, pxy[1]+15))
                #blockedFront
                text = font.render(f'BLOCKED:{ant.blockedFront}', True, (255,255,255))
                screen.blit(text, (pxy[0]+10, pxy[1]+30))
                #closest food
                text = font.render(f'CLOSEST F:{ant.ClossestFood}', True, (255,255,255))
                screen.blit(text, (pxy[0]+10, pxy[1]+45))
                #pheromone sensors
                # text = font.render(f'NEST PHER F:{ant.nestPherFront}', True, (255,255,255))
                # screen.blit(text, (pxy[0]+10, pxy[1]+60))
                # text = font.render(f'FOOD PHER F:{ant.foodPherFront}', True, (255,255,255))
                # screen.blit(text, (pxy[0]+10, pxy[1]+75))
                #close to food
                text = font.render(f'CLOSE To FOOD:{ant.closeToFood()}', True, (255,255,255))
                screen.blit(text, (pxy[0]+10, pxy[1]+90))
                #foodDir
                text = font.render(f'FOOD DIR:{ant.foodDir()}', True, (255,255,255))
                screen.blit(text, (pxy[0]+10, pxy[1]+105))
                
                #draw direction to food with line
                if ant.ClossestFood != [-1,-1]:
                    fpxy = self.WorldToScreen(ant.ClossestFood)
                    pygame.draw.line(screen, (0, 255, 0), (pxy[0], pxy[1]), (fpxy[0], fpxy[1]))
                
                
                
                
                #display the brain in a box in the right bottom corner
                #make three columns, one for all the optional inputs, one for the neurons and one for the outputs
                
                
                #draw brain drawbrain - bottom half overlay
            
                num_inputs = len(ant.InputSources)
                num_neurons = len(ant.neurons)
                num_outputs = len(ant.OutputDestinations)
                
                # Overlay covers bottom half of screen
                box_height = self.screenSize[1] // 2
                box_width = self.screenSize[0]
                box_top = self.screenSize[1] - box_height
                
                # Draw semi-transparent black background
                overlay = pygame.Surface((box_width, box_height), pygame.SRCALPHA)
                overlay.fill((0, 0, 0, 200))  # Black with 80% opacity
                screen.blit(overlay, (0, box_top))
                
                # Larger font for readability
                font = self._get_font(20)
                font_small = self._get_font(16)
                
                # Calculate spacing based on available height
                padding = 20
                usable_height = box_height - padding * 2
                input_spacing = usable_height // num_inputs
                input_spacing = min(input_spacing, 22)  # Cap spacing
                
                # Column positions (absolute x positions)
                col_inputs = 30                           # Inputs on left
                col_neurons = self.screenSize[0] // 2     # Neurons in center
                col_outputs = self.screenSize[0] - 120    # Outputs on right
                
                # Input sensor names (fuller names now that we have space)
                input_names = [
                    "direction", "prevDir", "blockedF", "foodDir", "foodFront", 
                    "oscillate", "random", "nestPherF", "foodPherF", "closeFood",
                    "nestPherL", "nestPherR", "nestPherB", "foodPherL", "foodPherR", 
                    "foodPherB", "hiveDir", "hiveDist", "carrying",
                    "terrainF", "terrainL", "terrainR", "terrainB",
                    "lastMove", "lastTurn", "bias", "trailDir", "trailStr"
                ]
                
                # Helper function: value to red-green color (val from -1 to 1)
                def value_to_color(val):
                    # Clamp value to -1 to 1 range
                    val = max(-1, min(1, val))
                    # Map -1 to 1 => 0 to 1
                    normalized = (val + 1) / 2
                    # Red (0) -> Yellow (0.5) -> Green (1)
                    if normalized < 0.5:
                        r = 255
                        g = int(255 * (normalized * 2))
                    else:
                        r = int(255 * (1 - (normalized - 0.5) * 2))
                        g = 255
                    return (r, g, 0)
                
                # Draw inputs (left column)
                inputs_start_y = box_top + padding
                for i in range(num_inputs):
                    y_pos = inputs_start_y + i * input_spacing
                    val = ant.InputSources[i]()
                    dot_color = value_to_color(val)
                    pygame.draw.circle(screen, dot_color, (col_inputs, y_pos), 5)
                    name = input_names[i] if i < len(input_names) else f"in{i}"
                    text = font_small.render(f'{name}: {val:.2f}', True, (255, 255, 255))
                    screen.blit(text, (col_inputs + 12, y_pos - 8))
                
                # Draw neurons (center column) - vertically centered
                neuron_spacing = 40
                neurons_total_height = num_neurons * neuron_spacing
                neuron_start_y = box_top + (box_height - neurons_total_height) // 2
                for i in range(num_neurons):
                    y_pos = neuron_start_y + i * neuron_spacing
                    neuron_val = ant.neurons[i]
                    dot_color = value_to_color(neuron_val)
                    pygame.draw.circle(screen, dot_color, (col_neurons, y_pos), 8)
                    text = font.render(f'N{i}: {neuron_val:.2f}', True, (255, 255, 255))
                    screen.blit(text, (col_neurons + 15, y_pos - 10))
                
                # Draw outputs (right column) - vertically centered
                output_names = ["MOVE", "TURN"]
                output_spacing = 50
                outputs_total_height = num_outputs * output_spacing
                output_start_y = box_top + (box_height - outputs_total_height) // 2
                for i in range(num_outputs):
                    y_pos = output_start_y + i * output_spacing
                    # Outputs don't have stored values, use neutral color (yellow)
                    pygame.draw.circle(screen, (255, 255, 0), (col_outputs, y_pos), 8)
                    name = output_names[i] if i < len(output_names) else f"OUT{i}"
                    text = font.render(f'{name}', True, (255, 255, 255))
                    screen.blit(text, (col_outputs + 15, y_pos - 10))
                    
                #draw the lines between the circles (synapses) using bezier curves
                for BR in ant.brain:
                    src = BR[0]
                    srcSel = BR[1]
                    dstSel = BR[2]
                    frc = BR[3]
                    dest = BR[4]
                    
                    finalForce = frc
                    
                    # Calculate start position (source)
                    if src:  # Source is an input sensor
                        xStart = col_inputs + 7
                        src_idx = srcSel % num_inputs
                        yStart = inputs_start_y + src_idx * input_spacing
                    else:  # Source is a neuron
                        xStart = col_neurons + 10
                        src_idx = srcSel % num_neurons
                        yStart = neuron_start_y + src_idx * neuron_spacing
                        finalForce = frc * ant.neurons[src_idx]
                    
                    # Calculate end position (destination)
                    if dest:  # Destination is an output
                        xEnd = col_outputs - 10
                        dst_idx = dstSel % num_outputs
                        yEnd = output_start_y + dst_idx * output_spacing
                    else:  # Destination is a neuron
                        xEnd = col_neurons - 10
                        dst_idx = dstSel % num_neurons
                        yEnd = neuron_start_y + dst_idx * neuron_spacing
                    
                    # Color based on force direction
                    if finalForce >= 0:
                        lineColor = (0, 255, 0)  # Green for positive
                    else:
                        lineColor = (255, 0, 0)  # Red for negative
                    
                    # Line thickness based on force magnitude (clamped 1-4)
                    lineThickness = max(1, min(4, int(abs(finalForce) * 4)))
                    
                    # Draw cubic bezier curve with two control points
                    # Special handling for neuron-to-neuron connections (same column)
                    is_neuron_to_neuron = (not src) and (not dest)
                    
                    if is_neuron_to_neuron:
                        # Both in neuron column - bow outward to the right
                        ctrl_offset = 60  # Fixed offset for the bow
                        ctrl1X = col_neurons + ctrl_offset  # Bow right from source
                        ctrl1Y = yStart
                        ctrl2X = col_neurons - ctrl_offset  # Bow right into dest
                        ctrl2Y = yEnd
                    else:
                        # Normal case: different columns
                        x_dist = abs(xEnd - xStart)
                        ctrl_offset = max(30, x_dist * 0.4)  # How far the control points extend
                        direction = 1 if xEnd >= xStart else -1
                        
                        ctrl1X = xStart + direction * ctrl_offset  # Away from source
                        ctrl1Y = yStart
                        ctrl2X = xEnd - direction * ctrl_offset    # Into destination
                        ctrl2Y = yEnd
                    
                    # Generate bezier curve points (cubic bezier)
                    num_segments = 16
                    bezier_points = []
                    for t_idx in range(num_segments + 1):
                        t = t_idx / num_segments
                        # Cubic bezier formula: B(t) = (1-t)³P0 + 3(1-t)²tP1 + 3(1-t)t²P2 + t³P3
                        inv_t = 1 - t
                        inv_t2 = inv_t * inv_t
                        inv_t3 = inv_t2 * inv_t
                        t2 = t * t
                        t3 = t2 * t
                        
                        bx = inv_t3 * xStart + 3 * inv_t2 * t * ctrl1X + 3 * inv_t * t2 * ctrl2X + t3 * xEnd
                        by = inv_t3 * yStart + 3 * inv_t2 * t * ctrl1Y + 3 * inv_t * t2 * ctrl2Y + t3 * yEnd
                        bezier_points.append((int(bx), int(by)))
                    
                    # Draw the bezier curve
                    if len(bezier_points) > 1:
                        pygame.draw.lines(screen, lineColor, False, bezier_points, lineThickness)

        # Draw the hive position with a cool spinning shape (draw last to avoid overlap)
        self.drawHive(screen, isPi)

        # Draw hover info for grid cell under mouse (not in Pi mode, click to show)
        if not isPi:
            mouse_pos = pygame.mouse.get_pos()
            if self.displayScale != 1.0:
                # Window is a scaled-down view: map mouse to render coordinates
                mouse_pos = (mouse_pos[0] * self.displayScale, mouse_pos[1] * self.displayScale)
            mouse_pressed = pygame.mouse.get_pressed()[0]  # Left mouse button
            current_time = time.time()
            
            # Update click time if mouse is pressed
            if mouse_pressed:
                self.hoverClickTime = current_time
            
            # Only show if within timeout period after click
            time_since_click = current_time - self.hoverClickTime
            if time_since_click < self.hoverTimeout:
                screen_width = screen.get_width()
                screen_height = screen.get_height()
                
                # Only show if mouse is within screen bounds
                if 0 <= mouse_pos[0] < screen_width and 0 <= mouse_pos[1] < screen_height:
                    world_pos = self.ScreenToWorld(mouse_pos)
                    wx, wy = world_pos
                    
                    # Get cell data from all grids
                    food_val = self.foodGrid.GetVal(wx, wy)
                    food = food_val if food_val not in (0, False, None) else 0
                    
                    nest_pher_val = self.nestPheromoneGrid.GetVal(wx, wy)
                    nest_pher = nest_pher_val if nest_pher_val not in (0, False, None) else 0
                    
                    food_pher_val = self.foodPheromoneGrid.GetVal(wx, wy)
                    food_pher = food_pher_val if food_pher_val not in (0, False, None) else 0
                    
                    terrain_val = self.terrainGrid.GetVal(wx, wy)
                    if terrain_val in (0, False, None):
                        terrain = 0
                        terrain_str = "0"
                    elif terrain_val == self.WALL_DENSITY:
                        terrain_str = "WALL"
                    else:
                        terrain = terrain_val
                        terrain_str = str(terrain)
                    
                    # Build info lines
                    info_lines = [
                        f"Pos: ({wx}, {wy})",
                        f"Food: {food}",
                        f"Nest Pher: {nest_pher:.2f}",
                        f"Food Pher: {food_pher:.2f}",
                        f"Terrain: {terrain_str}",
                    ]
                    
                    # Calculate box position (offset from mouse, keep on screen)
                    font = self._get_font(20)
                    box_width = 140
                    box_height = len(info_lines) * 18 + 10
                    box_x = mouse_pos[0] + 15
                    box_y = mouse_pos[1] + 15
                    
                    # Keep box on screen
                    if box_x + box_width > screen_width:
                        box_x = mouse_pos[0] - box_width - 5
                    if box_y + box_height > screen_height:
                        box_y = mouse_pos[1] - box_height - 5
                    
                    # Draw semi-transparent background
                    overlay = pygame.Surface((box_width, box_height), pygame.SRCALPHA)
                    overlay.fill((0, 0, 0, 180))
                    screen.blit(overlay, (box_x, box_y))
                    
                    # Draw info text
                    for i, line in enumerate(info_lines):
                        text = font.render(line, True, (255, 255, 255))
                        screen.blit(text, (box_x + 5, box_y + 5 + i * 18))
        
    def drawOverlays(self, screen, isPi=False):
        """Draw top-ants leaderboard and timeline overlays on top of HUD.
        Called separately from drawAnts so it can be drawn after the HUD."""
        if isPi:
            return
        
        screen_height = screen.get_height()
        # Both overlays are keypress-only (B = leaderboard, G = timeline) - no
        # screen-edge mouse triggers, so stray mouse position can't stamp them
        # into trail canvases / timelapse captures.
        show_stats = self.leaderboardVisible
        show_timeline = self.timelinePinned

        if show_stats:
            dataShow = self.BestAnts
            
            if len(dataShow) > 0:
                row_height = 12
                padding = 15
                max_rows_per_column = (screen_height - padding * 2) // row_height
                max_rows_per_column = max(1, max_rows_per_column)
                
                num_columns = (len(dataShow) + max_rows_per_column - 1) // max_rows_per_column
                column_width = 380
                
                overlay_width = num_columns * column_width + 40
                overlay_height = min(len(dataShow), max_rows_per_column) * row_height + padding
                overlay = pygame.Surface((overlay_width, overlay_height), pygame.SRCALPHA)
                overlay.fill((0, 0, 0, 153))
                screen.blit(overlay, (5, 5))
                
                ColorLookup = {"CL":(200, 0, 200), "M":(255, 200, 0), "CH":(0, 200, 0), "N":(255, 0, 0), "EM":(255, 100, 255), "HY":(100, 255, 255)}
                font = self._get_font('mono')
                
                for i, ant in enumerate(dataShow):
                    column = i // max_rows_per_column
                    row = i % max_rows_per_column
                    
                    x_offset = 10 + column * column_width
                    y_pos = 10 + row * row_height
                    
                    cloneParent = ant["antID"][2] if ant["antID"][2] != -1 else ''
                    liveMark = '*' if ant.get("live") else ''
                    textV = f'{liveMark}Food:{int(ant["food"]):03} Fit:{int(ant["fitness"]):03} ID:{ant["antID"][0]:06},{ant["antID"][1]},{cloneParent}'
                    textV = textV[:55]
                    
                    antColor = ant.get("color") or BrainToColor(ant["brain"])
                    antColor = (antColor[0], antColor[1], antColor[2])
                    
                    antType = ant["antID"][1]
                    color = (255, 255, 255)
                    if antType in ColorLookup:
                        color = ColorLookup[antType]
                    
                    text = font.render(textV, True, color)
                    screen.blit(text, (x_offset + 20, y_pos))
                    pygame.draw.rect(screen, antColor, (x_offset, y_pos, 10, 10))
        
        if show_timeline or self.timelinePinned:
            self.drawTimelineOverlay(screen, isPi)

    def drawHive(self, screen, isPi=False):
        """Draw a cool spinning hive visualization"""
        # Convert hive position to screen coordinates
        hive_screen_pos = self.WorldToScreen(self.hivePos)
        hive_x = int(hive_screen_pos[0])
        hive_y = int(hive_screen_pos[1])
        
        if isPi:
            # Simple thin red circle for Pi mode - minimal rendering
            pygame.draw.circle(screen, (255, 0, 0), (hive_x, hive_y), 10, 1)
            return
        
        # Get current time for animation
        current_time = time.time()
        
        # Create spinning effect - multiple rotating shapes
        rotation_speed = 2.0  # radians per second
        base_angle = current_time * rotation_speed
        
        # Draw multiple rotating hexagons/shapes of different sizes
        hive_colors = [(255, 215, 0), (255, 165, 0), (255, 140, 0)]  # Gold to orange gradient
        
        for layer in range(3):
            angle_offset = base_angle + (layer * math.pi / 3)  # Each layer rotates at different phase
            radius = 15 + (layer * 8)  # Different sizes
            color = hive_colors[layer]
            
            # Draw hexagon
            points = []
            for i in range(6):
                point_angle = angle_offset + (i * math.pi / 3)
                point_x = hive_x + math.cos(point_angle) * radius
                point_y = hive_y + math.sin(point_angle) * radius
                points.append((int(point_x), int(point_y)))
            
            # Draw the hexagon outline
            if len(points) >= 3:
                pygame.draw.polygon(screen, color, points, 2)
        
        # Draw central core - pulsating circle
        pulse_radius = 8 + int(3 * math.sin(current_time * 4))  # Pulsing effect
        pygame.draw.circle(screen, (255, 255, 0), (hive_x, hive_y), pulse_radius, 3)
        
        # Add some sparkle effects around the hive
        for i in range(8):
            sparkle_angle = base_angle * 0.5 + (i * math.pi / 4)
            sparkle_radius = 35 + int(5 * math.sin(current_time * 3 + i))
            sparkle_x = hive_x + math.cos(sparkle_angle) * sparkle_radius
            sparkle_y = hive_y + math.sin(sparkle_angle) * sparkle_radius
            
            # Draw small sparkles
            sparkle_size = 2 + int(math.sin(current_time * 6 + i))
            if sparkle_size > 0:
                pygame.draw.circle(screen, (255, 255, 255), (int(sparkle_x), int(sparkle_y)), sparkle_size)

    def updateFitnessHistory(self):
        """Update fitness history for timeline overlay"""
        if len(self.BestAnts) == 0:
            return
        
        # Sort BestAnts by fitness (highest first)
        sortedAnts = sorted(self.BestAnts, key=lambda x: x["fitness"], reverse=True)
        
        # Take every 10th ant from the best ants (up to 20 ants for performance)
        selectedAnts = []
        if self.families is not None:
            # One line per family slot: keep each color at the same position
            sortedAnts = sorted(sortedAnts, key=lambda x: x["color"])
            picks = range(len(sortedAnts))
        else:
            picks = range(0, min(len(sortedAnts), 200), 10)  # Every 10th ant, max 20 ants
        for i in picks:
            ant = sortedAnts[i]
            antColor = ant.get("color") or BrainToColor(ant["brain"])
            selectedAnts.append({
                "fitness": ant["fitness"],
                "color": (int(antColor[0]), int(antColor[1]), int(antColor[2])),
                "step": self.totalSteps
            })
        
        # Add snapshot to history. Cap to bound memory in long-running sessions
        # (timeline already downsamples for display, so older snapshots add no signal).
        self.fitnessHistory.append({
            "step": self.totalSteps,
            "ants": selectedAnts
        })
        MAX_HISTORY = 5000
        if len(self.fitnessHistory) > MAX_HISTORY:
            self.fitnessHistory = self.fitnessHistory[-MAX_HISTORY:]

    def drawTimelineOverlay(self, screen, isPi=False):
        """Draw fitness timeline overlay at bottom of screen"""
        if len(self.fitnessHistory) < 2:
            return

        # Downsample history to at most 200 points for rendering.
        # Full history is preserved in self.fitnessHistory - only the view is sampled.
        MAX_DISPLAY = 200
        if len(self.fitnessHistory) > MAX_DISPLAY:
            step = len(self.fitnessHistory) // MAX_DISPLAY
            history = self.fitnessHistory[::step]
        else:
            history = self.fitnessHistory

        screen_height = screen.get_height()
        screen_width = screen.get_width()

        # Timeline dimensions
        timeline_height = 120
        timeline_width = screen_width - 20
        timeline_x = 10
        timeline_y = screen_height - timeline_height - 10

        # Draw semi-transparent dark background
        overlay = pygame.Surface((timeline_width, timeline_height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 153))  # Black with 60% opacity
        screen.blit(overlay, (timeline_x, timeline_y))

        # Find min/max fitness for normalization
        all_fitness_values = []
        for snapshot in history:
            for ant in snapshot["ants"]:
                all_fitness_values.append(ant["fitness"])

        if len(all_fitness_values) == 0:
            return

        min_fitness = min(all_fitness_values)
        max_fitness = max(all_fitness_values)
        fitness_range = max_fitness - min_fitness

        if fitness_range == 0:
            fitness_range = 1  # Prevent division by zero

        # Draw timeline graph
        graph_height = timeline_height - 20
        graph_width = timeline_width - 20
        graph_x = timeline_x + 10
        graph_y = timeline_y + 10

        # Calculate time range
        if len(history) > 1:
            time_range = history[-1]["step"] - history[0]["step"]
            if time_range == 0:
                time_range = 1
        else:
            time_range = 1

        # Draw fitness lines for each ant position
        for snapshot_idx, snapshot in enumerate(history):
            if snapshot_idx == 0:
                continue  # Skip first snapshot (need previous point for line)

            prev_snapshot = history[snapshot_idx - 1]

            # Calculate x positions for current and previous snapshots
            curr_time_progress = (snapshot["step"] - history[0]["step"]) / time_range
            prev_time_progress = (prev_snapshot["step"] - history[0]["step"]) / time_range
            
            curr_x = graph_x + int(curr_time_progress * graph_width)
            prev_x = graph_x + int(prev_time_progress * graph_width)
            
            # Draw lines for each ant (match by position in sorted list)
            max_ants = min(len(snapshot["ants"]), len(prev_snapshot["ants"]))
            for ant_idx in range(max_ants):
                curr_ant = snapshot["ants"][ant_idx]
                prev_ant = prev_snapshot["ants"][ant_idx]
                
                # Normalize fitness to graph coordinates
                curr_fitness_norm = (curr_ant["fitness"] - min_fitness) / fitness_range
                prev_fitness_norm = (prev_ant["fitness"] - min_fitness) / fitness_range
                
                curr_y = graph_y + graph_height - int(curr_fitness_norm * graph_height)
                prev_y = graph_y + graph_height - int(prev_fitness_norm * graph_height)
                
                # Use current ant's brain color
                color = curr_ant["color"]
                
                # Draw line segment
                if abs(curr_x - prev_x) > 0 or abs(curr_y - prev_y) > 0:
                    pygame.draw.line(screen, color, (prev_x, prev_y), (curr_x, curr_y), 2)

    def drawPiBrainPanels(self, screen):
        """Pi-only 3-panel view for brain-debug mode.
        Top 1/3: top-ants list. Middle 1/3: fitness timeline. Bottom 1/3: simplified brain.
        Drawn directly on the high-res screen, bypassing the down-scaled renderSurface."""
        sw = screen.get_width()
        sh = screen.get_height()
        panel_h = sh // 3

        screen.fill((0, 0, 0))

        self._drawPiTopAntsPanel(screen, 0, 0, sw, panel_h)
        self._drawPiTimelinePanel(screen, 0, panel_h, sw, panel_h)
        self._drawPiBrainPanel(screen, 0, 2 * panel_h, sw, sh - 2 * panel_h)

    def _drawPiTopAntsPanel(self, screen, x, y, w, h):
        if not self.BestAnts:
            return
        font = self._get_font(20)
        row_h = 26
        pad = 6
        max_rows = max(1, (h - 2 * pad) // row_h)
        ants_sorted = sorted(self.BestAnts, key=lambda a: a.get("fitness", 0), reverse=True)
        for i, ant in enumerate(ants_sorted[:max_rows]):
            row_y = y + pad + i * row_h
            col = ant.get("color") or BrainToColor(ant["brain"])
            col = (int(col[0]), int(col[1]), int(col[2]))
            pygame.draw.rect(screen, col, (x + 6, row_y + 4, 14, 14))
            text = font.render(f'{int(ant.get("fitness", 0)):>7}  ID:{ant["antID"][0]}', True, (255, 255, 255))
            screen.blit(text, (x + 28, row_y))

    def _drawPiTimelinePanel(self, screen, x, y, w, h):
        history = self.fitnessHistory
        if len(history) < 2:
            return
        MAX_DISPLAY = 200
        if len(history) > MAX_DISPLAY:
            step = len(history) // MAX_DISPLAY
            history = history[::step]

        pad = 8
        gx = x + pad
        gy = y + pad
        gw = w - 2 * pad
        gh = h - 2 * pad

        all_fit = []
        for snap in history:
            for a in snap["ants"]:
                all_fit.append(a["fitness"])
        if not all_fit:
            return
        fmin = min(all_fit)
        fmax = max(all_fit)
        frng = max(1, fmax - fmin)
        trng = max(1, history[-1]["step"] - history[0]["step"])
        t0 = history[0]["step"]

        for i in range(1, len(history)):
            prev = history[i - 1]
            curr = history[i]
            cx = gx + int((curr["step"] - t0) / trng * gw)
            px = gx + int((prev["step"] - t0) / trng * gw)
            n = min(len(prev["ants"]), len(curr["ants"]))
            for k in range(n):
                cy = gy + gh - int((curr["ants"][k]["fitness"] - fmin) / frng * gh)
                py = gy + gh - int((prev["ants"][k]["fitness"] - fmin) / frng * gh)
                pygame.draw.line(screen, curr["ants"][k]["color"], (px, py), (cx, cy), 2)

    def _drawPiBrainPanel(self, screen, x, y, w, h):
        debug_ant = None
        for ant in self.ants:
            if ant.DebugBrain:
                debug_ant = ant
                break
        if debug_ant is None:
            return

        n_in = len(debug_ant.InputSources)
        n_neu = len(debug_ant.neurons)
        n_out = len(debug_ant.OutputDestinations)

        pad = 16
        col_in_x = x + pad + 8
        col_neu_x = x + w // 2
        col_out_x = x + w - pad - 8

        in_y0 = y + pad
        in_h = h - 2 * pad
        in_step = in_h / max(1, n_in)

        neu_block_h = max(1, n_neu) * 36
        neu_y0 = y + (h - neu_block_h) // 2
        neu_step = 36

        out_block_h = max(1, n_out) * 60
        out_y0 = y + (h - out_block_h) // 2
        out_step = 60

        def value_to_color(val):
            val = max(-1, min(1, val))
            normalized = (val + 1) / 2
            if normalized < 0.5:
                r = 255
                g = int(255 * (normalized * 2))
            else:
                r = int(255 * (1 - (normalized - 0.5) * 2))
                g = 255
            return (r, g, 0)

        def in_pos(idx):
            return (col_in_x, int(in_y0 + idx * in_step + in_step / 2))

        def neu_pos(idx):
            return (col_neu_x, int(neu_y0 + idx * neu_step + neu_step / 2))

        def out_pos(idx):
            return (col_out_x, int(out_y0 + idx * out_step + out_step / 2))

        # Synapses first (lines under dots)
        for BR in debug_ant.brain:
            src, srcSel, dstSel, frc, dest = BR[0], BR[1], BR[2], BR[3], BR[4]
            if src:
                sIdx = srcSel % n_in
                sx, sy = in_pos(sIdx)
                finalForce = frc
            else:
                sIdx = srcSel % n_neu
                sx, sy = neu_pos(sIdx)
                finalForce = frc * debug_ant.neurons[sIdx]
            if dest:
                dIdx = dstSel % n_out
                dx, dy = out_pos(dIdx)
            else:
                dIdx = dstSel % n_neu
                dx, dy = neu_pos(dIdx)
            color = (0, 255, 0) if finalForce >= 0 else (255, 0, 0)
            thickness = max(1, min(3, int(abs(finalForce) * 3)))
            pygame.draw.line(screen, color, (sx, sy), (dx, dy), thickness)

        # Input dots (small)
        for i in range(n_in):
            val = debug_ant.InputSources[i]()
            pygame.draw.circle(screen, value_to_color(val), in_pos(i), 5)

        # Neuron dots (medium)
        for i in range(n_neu):
            pygame.draw.circle(screen, value_to_color(debug_ant.neurons[i]), neu_pos(i), 9)

        # Output dots (yellow)
        for i in range(n_out):
            pygame.draw.circle(screen, (255, 255, 0), out_pos(i), 9)

    def drawLifeLines(self, screen, scroll_y, auto_stick):
        """Render the lifeline list. One row per dead ant, newest at the bottom.
        Each row: a brain-colored line scaled to lifespan, with X markers for pickups
        and O markers for deliveries, capped by | at death.

        Returns (clamped_scroll_y, total_height) so the caller can update its state.
        """
        ROW_H = 20
        LABEL_W = 220
        sw = screen.get_width()
        sh = screen.get_height()

        # Full-screen dim background to hide the simulation underneath
        bg = pygame.Surface((sw, sh), pygame.SRCALPHA)
        bg.fill((10, 10, 15, 240))
        screen.blit(bg, (0, 0))

        rows = self.deathLifeRecords
        total_h = len(rows) * ROW_H

        if auto_stick:
            scroll_y = max(0, total_h - sh)
        scroll_y = max(0, min(scroll_y, max(0, total_h - sh)))

        # Header
        font = self._get_font('mono')
        header_str = (f'  Lifelines  total:{len(rows)}  '
                      f'{"[FOLLOW]" if auto_stick else "[SCROLL]"}  '
                      f'L:close  F:toggle-follow  HOME/END:jump  wheel:scroll')
        pygame.draw.rect(screen, (30, 30, 35), (0, 0, sw, 18))
        screen.blit(font.render(header_str, True, (200, 200, 200)), (5, 1))

        if not rows:
            screen.blit(font.render('No ant deaths yet. Wait for ants to die...',
                                    True, (200, 200, 200)), (20, 30))
            return scroll_y, total_h

        # Visible row range
        first_idx = max(0, scroll_y // ROW_H)
        last_idx = min(len(rows), (scroll_y + sh) // ROW_H + 1)
        if last_idx <= first_idx:
            return scroll_y, total_h

        # Scale lifespans to the longest currently visible
        visible = rows[first_idx:last_idx]
        max_life = max((r["lifespan"] for r in visible), default=1) or 1

        line_x0 = 10
        line_x1 = max(line_x0 + 50, sw - LABEL_W)
        line_w_px = line_x1 - line_x0

        for i in range(first_idx, last_idx):
            r = rows[i]
            y_base = i * ROW_H - scroll_y + ROW_H // 2 + 18  # +18 for header
            life = max(1, r["lifespan"])
            color = tuple(r.get("color", (200, 200, 200)))
            life_pixels = max(1, int(line_w_px * (life / max_life)))
            x_end = line_x0 + life_pixels

            # Main line in brain color
            pygame.draw.line(screen, color, (line_x0, y_base), (x_end, y_base), 1)

            # Event markers
            birth = r["birth_step"]
            for ev in r.get("events", []):
                if not isinstance(ev, (list, tuple)) or len(ev) < 2:
                    continue
                ev_step, ev_kind = ev[0], ev[1]
                t = (ev_step - birth) / life if life > 0 else 0
                t = max(0.0, min(1.0, t))
                ex = line_x0 + int(t * life_pixels)
                if ev_kind == "pickup":
                    pygame.draw.line(screen, (255, 200, 0),
                                     (ex - 3, y_base - 3), (ex + 3, y_base + 3), 1)
                    pygame.draw.line(screen, (255, 200, 0),
                                     (ex - 3, y_base + 3), (ex + 3, y_base - 3), 1)
                elif ev_kind == "deliver":
                    pygame.draw.circle(screen, (0, 255, 100), (ex, y_base), 4, 1)

            # Death cap |
            pygame.draw.line(screen, color, (x_end, y_base - 5), (x_end, y_base + 5), 1)

            # Right-side label
            lbl = (f'#{r["antID"][0]:>5}  f={int(r["fitness_final"]):>5}  '
                   f'food={r["food_consumed"]:>2}  life={life}')
            screen.blit(font.render(lbl, True, (180, 180, 180)),
                        (line_x1 + 5, y_base - 7))

        return scroll_y, total_h

    def cullLeaderboard(self):
        """Remove the bottom 50% of the leaderboard to make room for new ants"""
        if len(self.BestAnts) < 2:
            print("Leaderboard too small to cull")
            return
        
        # Sort by fitness (highest first) to ensure we keep the best
        self.BestAnts = sorted(self.BestAnts, key=lambda x: x["fitness"], reverse=True)
        
        # Keep top 50%
        original_count = len(self.BestAnts)
        keep_count = original_count // 2
        self.BestAnts = self.BestAnts[:keep_count]
        
        # Reset the lowest leaderboard fitness tracker
        if len(self.BestAnts) > 0:
            self.lastLowestLeaderboardFitness = self.BestAnts[-1]["fitness"]
        else:
            self.lastLowestLeaderboardFitness = 0
        
        print(f"[LEADERBOARD CULLED] Removed {original_count - keep_count} ants, kept top {keep_count}")

    def closeDeathLog(self):
        """Flush and close the per-death JSONL log."""
        if self.deathLogFile is not None:
            try:
                self.deathLogFile.flush()
                self.deathLogFile.close()
            except Exception:
                pass
            self.deathLogFile = None

    def saveData(self):

        # Flush death log so the most recent deaths are durable on disk.
        if self.deathLogFile is not None:
            try:
                self.deathLogFile.flush()
                self._deathsSinceFlush = 0
            except Exception:
                pass

        # Update fitness history snapshot when saving
        # (families add one per round instead, and save their own state)
        if self.families is not None:
            self.families.save()
            return
        self.updateFitnessHistory()
        
        # Note: Duplicates are prevented at insertion time in update()
        # so no cleanup needed here
        
        #check to see if the data chenged from last time
        if self.BestAnts == self.LastBestAnts:
            # print('No changes to save')
            return
        
        self.LastBestAnts = self.BestAnts.copy()
        
        saveObj = {"BestAnts":self.BestAnts, "runID": self.runID}
        #today Timecode
        tCode = time.strftime("%Y%m%d-%H%M%S")
        filename = f'{self.runID}_{tCode}.json'
        os.makedirs(antz_paths.SNAPSHOTS, exist_ok=True)
        pathSave = os.path.join(antz_paths.SNAPSHOTS, filename)
        print(f'Saving to file: {filename}')
        try:
            with open(pathSave, 'w') as f:
                f.write(json.dumps(saveObj, indent=4))
        except Exception as e:
            print(f'Error saving file: {e}')

        # Rotate: keep only this run's newest few autosaves. saveData writes a
        # new timestamped file every cycle (~60s), each holding the full 200-ant
        # leaderboard, so without this the dataSave folder grows without bound
        # (tens of GB over a multi-day run). Max-retention means only the latest
        # save matters; a few are kept as a safety margin.
        self._pruneOldAutosaves(keep=5)
        return

    def _pruneOldAutosaves(self, keep=5):
        """Delete this run's older autosave files, keeping the newest `keep`.
        Filenames are {runID}_{YYYYMMDD-HHMMSS}.json, so sorting by name is
        chronological. Only touches THIS run's files - never other runs."""
        try:
            prefix = f'{self.runID}_'
            files = [f for f in os.listdir(antz_paths.SNAPSHOTS)
                     if f.startswith(prefix) and f.endswith('.json')]
            if len(files) <= keep:
                return
            files.sort()
            for old in files[:-keep]:
                try:
                    os.remove(os.path.join(antz_paths.SNAPSHOTS, old))
                except OSError:
                    pass
        except Exception:
            pass

    def generateReport(self):
        """Generate a diagnostic report analyzing the leaderboard for stagnation indicators."""
        
        if len(self.BestAnts) == 0:
            print("[REPORT] No ants on leaderboard yet, skipping report")
            return
        
        # Ensure reports folder exists
        if not os.path.exists('reports'):
            os.makedirs('reports')
        
        # Get a reference ant to access InputSources/OutputDestinations names
        ref_ant = Ant(self)
        input_names = [func.__name__ for func in ref_ant.InputSources]
        output_names = [func.__name__ for func in ref_ant.OutputDestinations]
        num_neurons = len(ref_ant.neurons)
        
        # === FITNESS DISTRIBUTION ===
        fitnesses = sorted([ant["fitness"] for ant in self.BestAnts])
        min_fit = fitnesses[0]
        max_fit = fitnesses[-1]
        median_fit = fitnesses[len(fitnesses) // 2]
        q25_fit = fitnesses[len(fitnesses) // 4]
        q75_fit = fitnesses[3 * len(fitnesses) // 4]
        avg_fit = sum(fitnesses) / len(fitnesses)
        
        # === BRAIN STATISTICS ===
        brain_sizes = [len(ant["brain"]) for ant in self.BestAnts]
        avg_brain_size = sum(brain_sizes) / len(brain_sizes)
        min_brain_size = min(brain_sizes)
        max_brain_size = max(brain_sizes)
        
        # Count hidden neuron usage (synapses that read from or write to hidden neurons)
        hidden_neuron_usage = []
        for ant in self.BestAnts:
            neurons_used = set()
            for synapse in ant["brain"]:
                # Handle both old (5-element) and new (6-element) synapse formats
                src, selectorSrc, selectorDst, frc, dest = synapse[:5]
                if not src:  # Reading from hidden neuron
                    neurons_used.add(selectorSrc)
                if not dest:  # Writing to hidden neuron
                    neurons_used.add(selectorDst)
            hidden_neuron_usage.append(len(neurons_used))
        avg_hidden_neurons = sum(hidden_neuron_usage) / len(hidden_neuron_usage) if hidden_neuron_usage else 0
        
        # === SENSOR USAGE (which inputs are connected) ===
        input_connections = {i: 0 for i in range(len(input_names))}
        output_connections = {i: 0 for i in range(len(output_names))}
        
        for ant in self.BestAnts:
            inputs_used = set()
            outputs_used = set()
            for synapse in ant["brain"]:
                # Handle both old (5-element) and new (6-element) synapse formats
                src, selectorSrc, selectorDst, frc, dest = synapse[:5]
                if src:  # Reading from input
                    if selectorSrc < len(input_names):
                        inputs_used.add(selectorSrc)
                if dest:  # Writing to output
                    if selectorDst < len(output_names):
                        outputs_used.add(selectorDst)
            for inp in inputs_used:
                input_connections[inp] += 1
            for out in outputs_used:
                output_connections[out] += 1
        
        # Calculate percentages
        total_ants = len(self.BestAnts)
        input_percentages = [(input_names[i], input_connections[i] / total_ants * 100) 
                            for i in range(len(input_names))]
        output_percentages = [(output_names[i], output_connections[i] / total_ants * 100) 
                             for i in range(len(output_names))]
        
        # Sort by usage
        input_percentages.sort(key=lambda x: x[1], reverse=True)
        output_percentages.sort(key=lambda x: x[1], reverse=True)
        
        # === LINEAGE / DIVERSITY ANALYSIS ===
        # Track unique original ancestors (antID[2] for clones, or antID[0] for originals)
        ancestor_counts = {}
        ant_types = {"N": 0, "CL": 0, "M": 0, "CH": 0, "EM": 0, "HY": 0, "L": 0, "other": 0}
        
        for ant in self.BestAnts:
            ant_type = ant["antID"][1]
            if ant_type in ant_types:
                ant_types[ant_type] += 1
            else:
                ant_types["other"] += 1
            
            # For clones, track the parent; for others, track themselves
            if ant_type == "CL" and ant["antID"][2] != -1:
                ancestor = ant["antID"][2]
            else:
                ancestor = ant["antID"][0]
            
            ancestor_counts[ancestor] = ancestor_counts.get(ancestor, 0) + 1
        
        unique_ancestors = len(ancestor_counts)
        
        # Find most dominant ancestors
        sorted_ancestors = sorted(ancestor_counts.items(), key=lambda x: x[1], reverse=True)
        top_ancestors = sorted_ancestors[:5]  # Top 5 ancestors
        
        # Calculate diversity index (0-1, higher = more diverse)
        # Using Simpson's diversity index: 1 - sum((n/N)^2)
        diversity_index = 1 - sum((count / total_ants) ** 2 for count in ancestor_counts.values())
        
        # === BRAIN SIMILARITY (sample comparison) ===
        # Compare top 10 brains to see how similar they are
        brain_similarity = 0
        if len(self.BestAnts) >= 2:
            comparisons = 0
            similarities = 0
            top_brains = self.BestAnts[:min(20, len(self.BestAnts))]
            for i in range(len(top_brains)):
                for j in range(i + 1, len(top_brains)):
                    # Convert synapses to tuples for hashing (JSON loads them as lists)
                    brain1 = set(tuple(s[:5]) for s in top_brains[i]["brain"])
                    brain2 = set(tuple(s[:5]) for s in top_brains[j]["brain"])
                    # Jaccard similarity
                    intersection = len(brain1 & brain2)
                    union = len(brain1 | brain2)
                    if union > 0:
                        similarities += intersection / union
                        comparisons += 1
            brain_similarity = similarities / comparisons if comparisons > 0 else 0
        
        # === STAGNATION INDICATORS ===
        steps_since_improvement = self.totalSteps - self.lastLeaderboardChangeStep
        stagnation_percent = (steps_since_improvement / self.stagnationThreshold) * 100
        
        # === BUILD REPORT ===
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        report_lines = [
            "=" * 70,
            f"DIAGNOSTIC REPORT - Run: {self.runID}",
            f"Generated: {timestamp} | Step: {self.totalSteps:,}",
            "=" * 70,
            "",
            ">>> STAGNATION INDICATORS <<<",
            f"  Steps since leaderboard improvement: {steps_since_improvement:,} / {self.stagnationThreshold:,} ({stagnation_percent:.1f}%)",
            f"  Diversity Index: {diversity_index:.3f} (0=all same, 1=all different)",
            f"  Unique Ancestors: {unique_ancestors} / {total_ants} ants",
            f"  Brain Similarity (top 20): {brain_similarity:.1%}",
            "",
            ">>> FITNESS DISTRIBUTION <<<",
            f"  Min: {min_fit:,.0f}  |  25%: {q25_fit:,.0f}  |  Median: {median_fit:,.0f}  |  75%: {q75_fit:,.0f}  |  Max: {max_fit:,.0f}",
            f"  Average: {avg_fit:,.1f}",
            f"  Fitness Spread (max-min): {max_fit - min_fit:,.0f}",
            "",
            ">>> BRAIN STATISTICS <<<",
            f"  Synapse count: Min={min_brain_size}, Avg={avg_brain_size:.1f}, Max={max_brain_size}",
            f"  Avg hidden neurons used: {avg_hidden_neurons:.1f} / {num_neurons}",
            "",
            ">>> ANT TYPES ON LEADERBOARD <<<",
            f"  New (N): {ant_types['N']}  |  Clone (CL): {ant_types['CL']}  |  Mutated (M): {ant_types['M']}",
            f"  Child (CH): {ant_types['CH']}  |  Evo-Mutated (EM): {ant_types['EM']}  |  Hybrid (HY): {ant_types['HY']}",
            f"  Loaded (L): {ant_types['L']}",
            "",
            ">>> SENSOR USAGE (% of ants using each input) <<<",
        ]
        
        # Add input usage (most used first)
        for name, pct in input_percentages:
            bar = "#" * int(pct / 5) + "-" * (20 - int(pct / 5))
            report_lines.append(f"  [{bar}] {pct:5.1f}%  {name}")
        
        report_lines.append("")
        report_lines.append(">>> OUTPUT USAGE (% of ants using each output) <<<")
        
        for name, pct in output_percentages:
            bar = "#" * int(pct / 5) + "-" * (20 - int(pct / 5))
            report_lines.append(f"  [{bar}] {pct:5.1f}%  {name}")
        
        report_lines.append("")
        report_lines.append(">>> TOP 5 DOMINANT LINEAGES <<<")
        for i, (ancestor_id, count) in enumerate(top_ancestors, 1):
            pct = count / total_ants * 100
            report_lines.append(f"  {i}. Ancestor #{ancestor_id}: {count} ants ({pct:.1f}%)")
        
        report_lines.append("")
        report_lines.append(">>> DIAGNOSIS <<<")
        
        # Provide automatic diagnosis
        issues = []
        if diversity_index < 0.3:
            issues.append("LOW DIVERSITY: Population has converged. Consider culling.")
        if brain_similarity > 0.7:
            issues.append("HIGH SIMILARITY: Top brains are nearly identical. Need more mutation.")
        if stagnation_percent > 50:
            issues.append("STAGNATION WARNING: No improvement in a while. May trigger evolution adjusters soon.")
        if unique_ancestors < 5:
            issues.append("FEW ANCESTORS: Only a handful of lineages remain. Diversity is critically low.")
        
        # Check sensor neglect
        neglected_inputs = [name for name, pct in input_percentages if pct < 10]
        if len(neglected_inputs) > len(input_names) // 2:
            issues.append(f"SENSOR NEGLECT: {len(neglected_inputs)} inputs used by <10% of ants.")
        
        if not issues:
            report_lines.append("  No major issues detected. Evolution appears healthy.")
        else:
            for issue in issues:
                report_lines.append(f"  [!] {issue}")
        
        report_lines.append("")
        report_lines.append("=" * 70)
        
        # Write report to file
        report_text = "\n".join(report_lines)
        tCode = time.strftime("%Y%m%d-%H%M%S")
        filename = f'{self.runID}_report_{tCode}.txt'
        filepath = f'reports/{filename}'
        
        try:
            with open(filepath, 'w') as f:
                f.write(report_text)
            print(f"[REPORT] Generated: {filename}")
        except Exception as e:
            print(f"[REPORT] Error writing report: {e}")
        
        # Also print a summary to console
        print(f"[REPORT] Diversity: {diversity_index:.2f} | Unique Ancestors: {unique_ancestors} | Brain Similarity: {brain_similarity:.1%}")
        
        self.lastReportStep = self.totalSteps


class Game:
    def __init__(self):
        print('Starting Game')
        #get arguments and see if it is a raspberry pi
        self.isPi = False
        self.drawPaths = False
        self.debugMode = False
        self.testMode = False
        self.headlessMode = False

        # Physical mode-cycle button (Pi only)
        self.viewModeIdx = 0          # 0 = normal, 1 = paths, 2 = brain debug
        self.modeButtonFlag = False   # set by GPIO callback, consumed by main loop
        self.modeButton = None        # gpiozero.Button instance, Pi only

        # Lifeline view (L key)
        self.showLifeLines = False
        self.lifeLineScroll = 0
        self.lifeLineAutoStick = False  # off by default; F key toggles follow-bottom
        self.modeButtonCooldown = 2.0 # seconds; ignore presses within this window of the last cycle (reed-switch chatter)
        self.lastModeChangeTime = 0.0
        
        self.maxAnts = 500
        self.targetFps = 6  # Target FPS for adaptive ant count
        
        # Pixel scaling for Pi mode - each logical pixel becomes NxN screen pixels
        # Set to 1 for normal resolution, 2 for half-res (4 pixels per logical pixel), etc.
        self.pixelScale = 1  # Default: no scaling
        self.downscaleDisplay = False  # Windowed: render full-res offscreen, show a smaller window

        self.screenSize = (1000, 1000)
        self.renderSize = (1000, 1000)  # Actual rendering resolution (may be smaller for scaled modes)
        #using argparse
        parser = argparse.ArgumentParser(description='Run the ant simulation')
        parser.add_argument('--pi', action='store_true', help='Run on a Raspberry Pi')
        parser.add_argument('--paths', action='store_true', help='Draw the paths of the ants')
        #add debug mode
        parser.add_argument('--debug', action='store_true', help='Debug mode')
        parser.add_argument('--scale', type=int, default=2, help='Pixel scale factor for Pi mode (1=full res, 2=half res, etc.)')
        parser.add_argument('--load', action='store_true', help='Load best ants from saved data files')
        parser.add_argument('--test', action='store_true', help='Test mode: 1 ant, 1 second delay, brain debug enabled')
        parser.add_argument('--headless', action='store_true', help='Headless mode: no rendering, runs as fast as possible')
        parser.add_argument('--fullscreen', action='store_true', help='Run fullscreen on the chosen monitor (auto-detect resolution)')
        parser.add_argument('--monitor', type=int, default=0, help='Monitor index for --fullscreen (0=primary, 1=second, ...)')
        parser.add_argument('--no-home-sense', action='store_true',
                            help='Ants get no built-in direction/distance to the nest (as in train.py)')
        parser.add_argument('--full-distance', action='store_true',
                            help='No curriculum: food at full distance from the start, no drops near the nest')
        parser.add_argument('--single-brain', type=str, default=None, metavar='FILE',
                            help='Monoculture test: seed ALL ants with one brain from this best-ants JSON file and disable evolution')
        parser.add_argument('--families', type=int, nargs='?', const=4, default=0, metavar='N',
                            help='Evolve N families of clones (default 4) that start from GPU-trained brains; --pi --load does this too')
        parser.add_argument('--colony', type=str, default=None, metavar='FILE',
                            help='GPU-trained colony file for --families (default: every file in colonies/)')
        parser.add_argument('--fresh-families', action='store_true',
                            help='Ignore the saved families and start again from the trained brains')
        parser.add_argument('--brain-rank', type=int, default=0,
                            help='Which ranked brain to use from --single-brain (0=highest fitness)')
        parser.add_argument('--profile', type=int, default=0, metavar='N',
                            help='Profile N frames with cProfile, print the hotspots, then exit')
        parser.add_argument('--capture', type=int, default=0, metavar='N',
                            help='Timelapse: save a PNG frame every N sim steps to <bulk>/captures/{runID}/ (graphical modes only)')
        parser.add_argument('--size', type=str, default=None, metavar='WxH',
                            help='Window/world size in pixels for windowed or headless mode, e.g. 2000x2000 (default 1000x1000; ignored with --pi / --fullscreen)')
        args = parser.parse_args()
        self.profileFrames = max(0, args.profile)

        # Timelapse capture state (--capture N)
        self.captureEvery = max(0, args.capture)
        self.captureDir = None      # created lazily once the runID exists
        self.captureCount = 0       # sequential frame counter (ffmpeg-friendly)
        self.nextCaptureStep = 0    # next totalSteps value to capture at

        # Custom window/world size (--size WxH); Pi and fullscreen modes pick
        # their own resolution, so it only applies to windowed/headless runs.
        if args.size and not args.pi and not args.fullscreen:
            try:
                w, h = args.size.lower().split('x')
                self.screenSize = (max(200, int(w)), max(200, int(h)))
                self.renderSize = self.screenSize
                print(f'World/window size set to {self.screenSize[0]}x{self.screenSize[1]}')
            except ValueError:
                print(f'Invalid --size "{args.size}" (expected WxH, e.g. 2000x2000) - using default {self.screenSize[0]}x{self.screenSize[1]}')
        self.fullscreenMode = False
        self.fullscreenMonitor = 0
        if args.fullscreen and not args.pi and not args.headless:
            self.fullscreenMode = True
            self.fullscreenMonitor = max(0, args.monitor)
            self.pixelScale = max(1, args.scale)
            # Must be set BEFORE pygame.init() / display.init().
            # Without this, SDL forces the exclusive-fullscreen window to minimize
            # whenever another app gains focus on Windows.
            os.environ['SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS'] = '0'
            os.environ['SDL_VIDEO_ALLOW_SCREENSAVER'] = '1'
            print(f'Fullscreen mode requested on monitor {self.fullscreenMonitor} (scale {self.pixelScale}x)')
        if args.pi:
            self.isPi = True
            print('Running on Raspberry Pi')
            self.screenSize = (480, 1920)
            # Apply pixel scaling for Pi mode
            self.pixelScale = max(1, args.scale)  # Minimum scale of 1
            print(f'Pixel scale: {self.pixelScale}x (each logical pixel = {self.pixelScale}x{self.pixelScale} screen pixels)')

        if args.paths:
            self.drawPaths = True
            print('Path Mode')

        if args.debug:
            print('Debug Mode')
            self.debugMode = True

        if args.test:
            print('Test Mode: 1 ant, 1 second delay, brain debug enabled')
            self.testMode = True
            self.maxAnts = 1

        if args.headless:
            print('Headless Mode: no rendering, running as fast as possible')
            self.headlessMode = True
        
        # if len(sys.argv) > 1:
        #     print('Arguments: ', sys.argv[1])
        #     if sys.argv[1] == "pi":
        #         isPi = True
        #         print('Running on Raspberry Pi')

        tileSize = 8  #smaller is slower

        # Skip pygame initialization in headless mode
        if not self.headlessMode:
            pygame.init()
                    
            if self.isPi:
                print('Starting display on PI')
                pygame.display.init()
                pygame.display.list_modes()
                os.environ["SDL_VIDEODRIVER"] = "rbcon" # or maybe 'fbcon'
                #set display environment variables
                os.environ["DISPLAY"] = ":0.0"
                # Set up display at full screen resolution
                self.screen = pygame.display.set_mode(self.screenSize, pygame.FULLSCREEN)
                
                # Create a smaller render surface for scaled mode
                # Each logical pixel will be pixelScale x pixelScale screen pixels
                self.renderSize = (self.screenSize[0] // self.pixelScale, self.screenSize[1] // self.pixelScale)
                self.renderSurface = pygame.Surface(self.renderSize)
                print(f'Render size: {self.renderSize} -> scaled to {self.screenSize}')
                
                # Initialize Pygame
                print('Hiding cursor')
                pygame.mouse.set_visible(False) # Hide cursor here

                self.maxAnts = 80
                # Adjust tile size for the scaled render resolution
                # Smaller render surface needs proportionally larger tiles to maintain same grid density
                tileSize = 25 // self.pixelScale
                if tileSize < 5:
                    tileSize = 5  # Minimum tile size
                print(f'Tile size adjusted to: {tileSize}')

                if GPIOZERO_AVAILABLE:
                    try:
                        self.modeButton = GPIOButton(17, pull_up=True, bounce_time=0.05)
                        self.modeButton.when_pressed = self._onModeButtonPressed
                        print("Mode-cycle button bound to GPIO 17")
                    except Exception as e:
                        print(f"GPIO button init failed: {e}")
                        self.modeButton = None

            elif self.fullscreenMode:
                pygame.display.init()
                try:
                    desktop_sizes = pygame.display.get_desktop_sizes()
                except Exception as e:
                    print(f'get_desktop_sizes failed ({e}), falling back to current display mode')
                    desktop_sizes = []
                if not desktop_sizes:
                    info = pygame.display.Info()
                    desktop_sizes = [(info.current_w, info.current_h)]
                print(f'Detected {len(desktop_sizes)} monitor(s): {desktop_sizes}')
                idx = self.fullscreenMonitor if self.fullscreenMonitor < len(desktop_sizes) else 0
                self.screenSize = desktop_sizes[idx]
                print(f'Using monitor {idx} at {self.screenSize}')
                try:
                    self.screen = pygame.display.set_mode(self.screenSize, pygame.FULLSCREEN, display=idx)
                except TypeError:
                    self.screen = pygame.display.set_mode(self.screenSize, pygame.FULLSCREEN)
                self.renderSize = (self.screenSize[0] // self.pixelScale, self.screenSize[1] // self.pixelScale)
                if self.pixelScale > 1:
                    self.renderSurface = pygame.Surface(self.renderSize)
                else:
                    self.renderSurface = self.screen
                pygame.mouse.set_visible(False)
                print(f'Render size: {self.renderSize} -> scaled to {self.screenSize}')

            else:
                # Windowed mode. If the requested world size doesn't fit on the
                # desktop (e.g. --size 2000x2000 for a timelapse), render
                # offscreen at FULL resolution and show a scaled-down window.
                # Timelapse captures save the full-res render surface, so the
                # display size never affects recording quality.
                self.renderSize = self.screenSize
                try:
                    dw, dh = pygame.display.get_desktop_sizes()[0]
                except Exception:
                    info = pygame.display.Info()
                    dw, dh = info.current_w, info.current_h
                avail_w = int(dw * 0.92)   # leave room for taskbar / title bar
                avail_h = int(dh * 0.88)
                if self.renderSize[0] > avail_w or self.renderSize[1] > avail_h:
                    fit = min(avail_w / self.renderSize[0], avail_h / self.renderSize[1])
                    window = (max(200, int(self.renderSize[0] * fit)),
                              max(200, int(self.renderSize[1] * fit)))
                    self.screen = pygame.display.set_mode(window)
                    self.renderSurface = pygame.Surface(self.renderSize)
                    self.downscaleDisplay = True
                    print(f'Window scaled down to {window[0]}x{window[1]} to fit the desktop '
                          f'(render/capture resolution stays {self.renderSize[0]}x{self.renderSize[1]})')
                else:
                    self.screen = pygame.display.set_mode(self.screenSize)
                    self.renderSurface = self.screen  # No scaling needed, render directly to screen
                
                
            self.clock = pygame.time.Clock()

           
        print('Creating Ant Colony')
        # Use renderSize for the ant colony so the grid matches the render resolution
        self.antColony = AntColony(self.renderSize, self.maxAnts, tileSize, isPi=self.isPi)

        # When the window is a scaled-down view of the full-res render surface,
        # mouse coordinates arrive in window space - give the colony the factor
        # to map them back to render space (used for clicks / hover cell info).
        if self.downscaleDisplay:
            self.antColony.displayScale = self.renderSize[0] / self.screen.get_width()

        # Run manifest: record this run's context (flags, world size, capture
        # interval, code commit) so the history viewer and analyzers never
        # have to infer it from the data afterwards.
        try:
            import subprocess
            try:
                commit = subprocess.check_output(
                    ['git', 'rev-parse', '--short', 'HEAD'],
                    stderr=subprocess.DEVNULL, timeout=5).decode().strip()
            except Exception:
                commit = None
            manifest = {
                "runID": self.antColony.runID,
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "argv": sys.argv[1:],
                "commit": commit,
                "worldTiles": [self.antColony.width, self.antColony.height],
                "renderSize": list(self.renderSize),
                "tileSize": self.antColony.TileSize,
                "maxFood": self.antColony.maxFood,
                "maxAnts": self.maxAnts,
                "isPi": self.isPi,
                "headless": self.headlessMode,
                "captureEvery": self.captureEvery,
                "singleBrain": args.single_brain,
            }
            with open(os.path.join('dataSave', f'{self.antColony.runID}.manifest.json'), 'w') as mf:
                json.dump(manifest, mf, indent=1)
        except Exception as e:
            print(f"[MANIFEST] write failed: {e}")

        # Pi-mode food/terrain tuning is applied inside AntColony.__init__ (before
        # the first terrain is generated); just report it here.
        if self.isPi:
            print(f'Pi mode: food min distance from hive set to {self.antColony.minFoodHiveDist}, '
                  f'hive clear/soft radius {self.antColony.hiveClearRadius}/{self.antColony.hiveSoftRadius}')

        # Set path mode on colony if drawPaths is enabled
        self.antColony.pathMode = self.drawPaths
        
        # Seed the colony: single-brain monoculture test, mixed best-ants load, or fresh.
        if args.no_home_sense:
            self.antColony.homeSenseEnabled = False
            print('[SIM] Home sense OFF: nest scent is the only way home')
        if args.full_distance:
            self.antColony.curriculumEnabled = False
            print('[SIM] Curriculum OFF: food at full distance')
        use_families = args.families or (4 if args.pi and args.load else 0)
        if args.single_brain:
            use_families = 0
        if use_families:
            # Families are bred without the built-in home compass, as trained.
            import families
            self.antColony.homeSenseEnabled = False
            try:
                self.antColony.families = families.FamilyEvolution(
                    self.antColony, use_families, args.colony, args.fresh_families)
            except RuntimeError as e:
                print(f'[FAMILIES] {e} - using the old way instead')
                self.antColony.homeSenseEnabled = not args.no_home_sense
                use_families = 0
        if use_families:
            pass
        elif args.single_brain:
            self.antColony.LoadSingleBrain(self.maxAnts, args.single_brain, args.brain_rank)
        elif args.load:
            self.antColony.LoadBestAnts( self.maxAnts )
        else:
            print('Starting fresh (use --load to load saved ants)')

        # Enable brain debug mode in test mode
        if self.testMode:
            self.antColony.toggleBrainDebug()

        #first run update 20000 times
        lastPercent = 0
        # Skip the random-ant injection in monoculture mode - the colony must stay
        # pure clones of the single test brain.
        if self.isPi == False and not self.testMode and not args.single_brain and not use_families:
            newAnts = 500
            #add new ants before training
            print(f'Adding {newAnts} new random ants')
            for i in range(newAnts):
                self.antColony.add_ant(brain=None, startP=self.antColony.hivePos)
            
            # Skip pre-training in headless mode - it will train during run
            if not self.headlessMode:
                numRuns = 0
                maxFoodFound = 0
                print('Pre-Training Ants')
                for i in range(numRuns):
                # numRuns = 0
                # while maxFoodFound < 10:
                    # numRuns += 1
                    #print every 10 percent
                    # percentN = int(i/numRuns * 100)
                    # if percentN != lastPercent:
                    if i % 100 == 0:
                        # print(f'Training: {percentN}%')
                        print(f'Runs: {i}  MaxFood: {maxFoodFound}')
                        print(f"Total Dead Ants: {self.antColony.totalDeadAnts}")
                        # print(f'Time(ms): {self.antColony.UpdateTime * 1000}')
                        # lastPercent = percentN
                    
                    self.antColony.update()
                    if len(self.antColony.BestAnts) > 0:
                        maxFoodFound = self.antColony.BestAnts[0]["food"]
                    else:
                        maxFoodFound = 0
        print("Game Ready")

    def _onModeButtonPressed(self):
        # Runs in gpiozero's thread - only set a flag, never mutate sim state here.
        self.modeButtonFlag = True

    def _releaseGpio(self):
        if self.modeButton is not None:
            try:
                self.modeButton.close()
            except Exception:
                pass
            self.modeButton = None

    def _cycleViewMode(self):
        self.viewModeIdx = (self.viewModeIdx + 1) % 3
        target_paths = (self.viewModeIdx == 1)
        target_debug = (self.viewModeIdx == 2)

        # If we're trying to enter debug but the colony is empty, skip the debug step
        # so the user doesn't end up staring at a blank brain panel.
        if target_debug and len(self.antColony.ants) == 0:
            print("View mode: skipping debug (no ants yet)")
            self.viewModeIdx = 0
            target_paths = False
            target_debug = False

        self.drawPaths = target_paths
        self.antColony.pathMode = target_paths

        if self.antColony.brainDebugEnabled != target_debug:
            self.antColony.toggleBrainDebug()

        print(f"View mode -> {['normal', 'paths', 'debug'][self.viewModeIdx]}")

    def run(self):

        running = True
        print('Running PYGAME instance now')
        ticks = 0
        profiler = None
        if self.profileFrames:
            import cProfile
            profiler = cProfile.Profile()
            print(f'[PROFILE] Profiling {self.profileFrames} frames, then exiting...')
            profiler.enable()
        while running:

     
            ticks += 1

            #dubug only
            if self.debugMode:
                if ticks % 10 == 0:
                    print(f'Ticks: {ticks}')
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.MOUSEWHEEL and self.showLifeLines:
                    # Any scroll input takes the view out of follow-bottom mode so the
                    # user can read at their own pace. F re-enables follow.
                    self.lifeLineScroll -= event.y * 60
                    self.lifeLineAutoStick = False
                if event.type == pygame.MOUSEBUTTONDOWN:
                    # Right-click to add food at mouse position
                    if event.button == 3:  # Right mouse button
                        mouse_pos = pygame.mouse.get_pos()
                        ds = self.antColony.displayScale
                        if ds != 1.0:
                            # Window is a scaled-down view: map to render coords
                            mouse_pos = (mouse_pos[0] * ds, mouse_pos[1] * ds)
                        world_pos = self.antColony.ScreenToWorld(mouse_pos)
                        wx, wy = int(world_pos[0]), int(world_pos[1])
                        # Add food at this position (increment by 5)
                        if 0 <= wx < self.antColony.width and 0 <= wy < self.antColony.height:
                            current_food = self.antColony.foodGrid.GetVal(wx, wy)
                            self.antColony.foodGrid.SetVal(wx, wy, current_food + 5)
                            self.antColony.foodSpatialIndex.add(wx, wy)
                            print(f'Added food at ({wx}, {wy}) - now {current_food + 5}')
                if event.type == pygame.KEYDOWN:
                    # H key - reduce max ants by 50%
                    if event.key == pygame.K_h:
                        self.maxAnts = max(10, self.maxAnts // 2)
                        self.antColony.maxAnts = self.maxAnts
                        print(f'Reduced max ants to {self.maxAnts}')
                    # T key - toggle trail view mode
                    if event.key == pygame.K_t:
                        self.drawPaths = not self.drawPaths
                        self.antColony.pathMode = self.drawPaths
                        print(f'Trail view mode: {"ON" if self.drawPaths else "OFF"}', flush=True)
                    # P key - toggle brain debug mode
                    if event.key == pygame.K_p:
                        self.antColony.toggleBrainDebug()
                    # L key - toggle lifeline view (per-ant timeline of pickup/deliver/death)
                    if event.key == pygame.K_l:
                        self.showLifeLines = not self.showLifeLines
                        # Open in scroll-mode anchored at the bottom so the user can see
                        # the most recent deaths but they don't flicker by.
                        if self.showLifeLines:
                            self.lifeLineAutoStick = False
                        print(f'Lifelines view: {"ON" if self.showLifeLines else "OFF"}', flush=True)
                    # F: toggle follow-bottom mode
                    # HOME: jump to top (oldest)
                    # END: jump to bottom (latest) WITHOUT enabling follow
                    if self.showLifeLines:
                        if event.key == pygame.K_f:
                            self.lifeLineAutoStick = not self.lifeLineAutoStick
                            print(f'Lifelines follow-bottom: {"ON" if self.lifeLineAutoStick else "OFF"}', flush=True)
                        elif event.key == pygame.K_HOME:
                            self.lifeLineScroll = 0
                            self.lifeLineAutoStick = False
                        elif event.key == pygame.K_END:
                            # Snap to bottom once, but don't keep following
                            self.lifeLineAutoStick = False
                            self.lifeLineScroll = 10**9  # clamped in drawLifeLines
                    # +/= key - increase target FPS
                    if event.key == pygame.K_EQUALS or event.key == pygame.K_PLUS or event.key == pygame.K_KP_PLUS:
                        self.targetFps = min(60, self.targetFps + 1)
                        print(f'Target FPS: {self.targetFps}')
                    # - key - decrease target FPS
                    if event.key == pygame.K_MINUS or event.key == pygame.K_KP_MINUS:
                        self.targetFps = max(1, self.targetFps - 1)
                        print(f'Target FPS: {self.targetFps}')
                    # C key - cull bottom 50% of leaderboard
                    if event.key == pygame.K_c:
                        self.antColony.cullLeaderboard()
                    # V key - toggle path recording (SVG/PDF export for a plotter)
                    if event.key == pygame.K_v:
                        self.antColony.toggleRecording()
                    # G key - toggle the bottom fitness timeline graph
                    if event.key == pygame.K_g:
                        self.antColony.timelinePinned = not self.antColony.timelinePinned
                        print(f'Timeline graph: {"ON" if self.antColony.timelinePinned else "OFF"}', flush=True)
                    # B key - toggle the top-ants leaderboard popup (keypress only,
                    # no mouse-hover trigger - it was ending up in timelapse frames)
                    if event.key == pygame.K_b:
                        self.antColony.leaderboardVisible = not self.antColony.leaderboardVisible
                        print(f'Leaderboard: {"ON" if self.antColony.leaderboardVisible else "OFF"}', flush=True)

            #run 5 times between each draw
            #not in pi mode
            if self.testMode or (self.antColony.brainDebugEnabled and not self.isPi):
                # Test mode or desktop brain debug: single update per frame (don't skip updates)
                self.antColony.update()
            elif self.drawPaths and not self.isPi:
                # Trail mode: single update per frame so path lines are smooth (no jumps)
                self.antColony.update()
            elif not self.isPi:
                for i in range(5):
                    self.antColony.update()
            else:
                self.antColony.update()

            fps = self.clock.get_fps()
           

            pi_brain_view = self.isPi and self.antColony.brainDebugEnabled

            if pi_brain_view:
                # Pi brain-debug: 3-panel view drawn directly on the high-res screen.
                # Skip the down-scaled renderSurface entirely so the brain is sharp.
                self.antColony.drawPiBrainPanels(self.screen)
            else:
                if self.drawPaths:
                    self.antColony.drawPaths(self.renderSurface, isPi=self.isPi)
                else:
                    self.antColony.drawAnts(self.renderSurface, isPi=self.isPi)

                # Scale up the render surface to the screen if using pixel scaling
                if (self.isPi or self.fullscreenMode) and self.pixelScale > 1:
                    # Use NEAREST neighbor scaling to maintain sharp pixels (no blurring)
                    scaled_surface = pygame.transform.scale(self.renderSurface, self.screenSize)
                    self.screen.blit(scaled_surface, (0, 0))
                elif self.downscaleDisplay:
                    # Full-res offscreen render shown in a smaller window
                    scaled_surface = pygame.transform.smoothscale(self.renderSurface, self.screen.get_size())
                    self.screen.blit(scaled_surface, (0, 0))
                elif self.renderSurface is not self.screen:
                    # Non-Pi mode with separate render surface (shouldn't happen normally)
                    self.screen.blit(self.renderSurface, (0, 0))

            # Timelapse capture (--capture N): save a frame every N sim steps.
            # Saves the RENDER surface (full resolution even when the window is
            # scaled down) before the HUD/overlays are drawn on the display, so
            # frames are clean world views ready to assemble into a video.
            if self.captureEvery > 0 and self.antColony.totalSteps >= self.nextCaptureStep:
                if self.captureDir is None:
                    self.captureDir = os.path.join(antz_paths.CAPTURES, self.antColony.runID)
                    os.makedirs(self.captureDir, exist_ok=True)
                    print(f'[CAPTURE] Timelapse frames -> {self.captureDir} (every {self.captureEvery} steps)')
                self.captureCount += 1
                pygame.image.save(self.renderSurface, os.path.join(self.captureDir, f'frame_{self.captureCount:06d}.png'))
                self.nextCaptureStep = self.antColony.totalSteps + self.captureEvery

            # Draw HUD stats in top-left corner (not affected by scaling)
            if not self.drawPaths and not pi_brain_view:
                font = self.antColony._get_font(26)
                hud_x = 10
                hud_y = 10
                fps_text = font.render(f'FPS: {fps:.1f}/{self.targetFps}', True, (255, 255, 255))
                self.screen.blit(fps_text, (hud_x, hud_y))
                ants_text = font.render(f'Ants: {len(self.antColony.ants)}/{self.maxAnts}', True, (255, 255, 255))
                self.screen.blit(ants_text, (hud_x, hud_y + 20))
                total_food = self.antColony.foodGrid.sumValues()
                food_text = font.render(f'Food: {total_food}', True, (255, 255, 255))
                self.screen.blit(food_text, (hud_x, hud_y + 40))
                mut_pct = int(self.antColony.mutationRate * 100)
                mut_text = font.render(f'Mut: {mut_pct}% ([/])', True, (255, 255, 255))
                self.screen.blit(mut_text, (hud_x, hud_y + 60))
            
            # Draw top-ants overlay and timeline on top of HUD
            self.antColony.drawOverlays(self.screen, isPi=self.isPi)

            # Lifeline overlay (L key) - drawn last so it covers everything else
            if self.showLifeLines:
                self.lifeLineScroll, _ = self.antColony.drawLifeLines(
                    self.screen, self.lifeLineScroll, self.lifeLineAutoStick
                )

            # Recording indicator (V key) - always visible, even in path/trail view
            ac = self.antColony
            if ac.recording or ac.recordDraining:
                rfont = ac._get_font(26)
                if ac.recording:
                    rlabel = f'● REC  paths:{len(ac.recordedPaths)}  live:{ac.recordLiveCount}'
                    rcol = (255, 60, 60)
                else:
                    rlabel = f'■ SAVING  live:{ac.recordLiveCount}  paths:{len(ac.recordedPaths)}'
                    rcol = (255, 180, 60)
                rtext = rfont.render(rlabel, True, rcol)
                self.screen.blit(rtext, (10, self.screenSize[1] - 34))

            # Draw battery indicator directly on screen (not affected by scaling)
            # Minimal 20px bar on bottom edge, no text
            if self.isPi and PISUGAR_AVAILABLE:
                battery_bar_height = 7
                battery_bar_y = self.screenSize[1] - battery_bar_height
                battery_bar_width = self.screenSize[0]
                battery_level = self.antColony.batteryLevel
                
                if battery_level > 0:
                    battery_width = int((battery_level / 100.0) * battery_bar_width)
                    
                    # Color based on battery level
                    if battery_level > 50:
                        battery_color = (0, 255, 0)  # Green
                    elif battery_level > 20:
                        battery_color = (255, 255, 0)  # Yellow
                    else:
                        battery_color = (255, 0, 0)  # Red
                    
                    pygame.draw.rect(self.screen, battery_color, (0, battery_bar_y, battery_width, battery_bar_height))

            # KEY PRESSES
            keys = pygame.key.get_pressed()

            # Physical mode-cycle button (Pi only) - consume flag set by gpiozero callback.
            # Drop presses within the cooldown window so reed-switch chatter doesn't double-cycle.
            if self.modeButtonFlag:
                self.modeButtonFlag = False
                if time.time() - self.lastModeChangeTime >= self.modeButtonCooldown:
                    self._cycleViewMode()
                    self.lastModeChangeTime = time.time()

            # Quit application with Q key or ESC key
            if keys[pygame.K_q] or keys[pygame.K_ESCAPE]:
                print("Quitting application...")
                running = False

            # Shutdown raspberry pi with X key (only in pi mode)
            if keys[pygame.K_x] and self.isPi:
                print("Shutting down Raspberry Pi...")
                self.antColony.saveData()  # Save data before shutdown
                self._releaseGpio()
                pygame.quit()
                os.system("sudo shutdown -h now")
                return

            if keys[pygame.K_s]:
                self.antColony.saveData()

            if keys[pygame.K_r]:
                self.antColony.reset_world()
                
            if keys[pygame.K_u]:
                percentDone = 0
                for i in range(1000):
                    nowPercent = int(i/1000 * 100)
                    if nowPercent != percentDone:
                        print(f'FAST TRAINING: {nowPercent}%')
                        percentDone = nowPercent
                    self.antColony.update()

            # # if you hit key R, add 1000 random ants
            # if keys[pygame.K_r]:
            #     for i in range(10000):
            #         self.antColony.add_ant(brain=None, startP=self.antColony.hivePos)
            
            # Adjust mutation rate with [ and ] keys
            if keys[pygame.K_LEFTBRACKET]:
                self.antColony.mutationRate = max(0.01, round(self.antColony.mutationRate - 0.05, 2))
            if keys[pygame.K_RIGHTBRACKET]:
                self.antColony.mutationRate = min(1.0, round(self.antColony.mutationRate + 0.05, 2))

            #add key will add 1000 ants
            if keys[pygame.K_a]:
                #make max ants 1000
                self.maxAnts += 1000
                self.antColony.maxAnts = self.maxAnts
                # for i in range(1000):
                #     self.antColony.add_ant(brain=None, startP=self.antColony.hivePos)

            ###
            
            # Adaptive ant count based on FPS (skip in test mode)
            if self.testMode or fps == 0:
                pass  # Test mode keeps 1 ant; fps is 0 until the first 10 frames are timed
            else:
                # Calculate deviation from target FPS
                fps_deviation = fps - self.targetFps
                deviation_threshold = self.targetFps * 0.2  # 20% tolerance band
                
                if fps_deviation < -deviation_threshold:
                    # FPS too low - reduce ants proportionally
                    reduction = max(1, int(abs(fps_deviation) * 0.5))
                    self.maxAnts -= reduction
                    min_ants = 50 if self.isPi else 100  # 10 was too sparse on Pi
                    if self.maxAnts < min_ants:
                        self.maxAnts = min_ants
                    self.antColony.maxAnts = self.maxAnts
                elif fps_deviation > deviation_threshold:
                    # FPS too high - add ants proportionally
                    addition = max(1, int(fps_deviation * 0.5))
                    self.maxAnts += addition
                    max_ants = 200 if self.isPi else 10000
                    if self.maxAnts > max_ants:
                        self.maxAnts = max_ants
                    self.antColony.maxAnts = self.maxAnts

            pygame.display.flip()
            # self.clock.tick(120)
            if self.testMode or (self.antColony.brainDebugEnabled and not self.isPi):
                self.clock.tick(1)  # 1 FPS = 1 second delay per frame for debugging
            else:
                self.clock.tick()

            # Profiling mode: stop after N frames, dump hotspots, exit
            if profiler is not None and ticks >= self.profileFrames:
                profiler.disable()
                import pstats, io
                for sortkey in ('tottime', 'cumtime'):
                    s = io.StringIO()
                    ps = pstats.Stats(profiler, stream=s)
                    ps.sort_stats(sortkey).print_stats(30)
                    print(f'\n===== PROFILE ({sortkey}) top 30 =====')
                    # Keep console output ASCII-safe
                    print(s.getvalue().encode('ascii', 'replace').decode('ascii'))
                try:
                    profiler.dump_stats('dataSave/profile_last.pstats')
                    print('[PROFILE] Raw stats saved to dataSave/profile_last.pstats')
                except Exception as e:
                    print(f'[PROFILE] Could not save stats file: {e}')
                running = False

        self._releaseGpio()
        self.antColony.closeDeathLog()
        pygame.quit()

    def run_headless(self):
        """Run simulation without rendering - as fast as possible"""
        print('Running in HEADLESS mode (no rendering)')
        print('Press Ctrl+C to stop and save')
        
        running = True
        last_report_time = time.time()
        last_save_time = time.time()
        updates_since_report = 0
        
        try:
            while running:
                self.antColony.update()
                updates_since_report += 1
                
                current_time = time.time()
                
                # Report progress every 5 seconds
                if current_time - last_report_time >= 5.0:
                    elapsed = current_time - last_report_time
                    updates_per_sec = updates_since_report / elapsed
                    
                    best_fitness = 0
                    if len(self.antColony.BestAnts) > 0:
                        best_fitness = self.antColony.BestAnts[0].get("fitness", 0)
                    
                    print(f'[Headless] Steps: {self.antColony.totalSteps} | '
                          f'Updates/sec: {updates_per_sec:.1f} | '
                          f'Ants: {len(self.antColony.ants)} | '
                          f'Leaderboard: {len(self.antColony.BestAnts)} | '
                          f'Best Fitness: {best_fitness}', flush=True)
                    
                    last_report_time = current_time
                    updates_since_report = 0
                
                # Auto-save every 60 seconds
                if current_time - last_save_time >= 60.0:
                    self.antColony.saveData()
                    last_save_time = current_time
                    
        except KeyboardInterrupt:
            print('\nStopping headless mode...')
        except Exception as e:
            print(f'ERROR in headless mode: {e}', flush=True)
            import traceback
            traceback.print_exc()
        
        # Save before exit
        print('Saving data...')
        self.antColony.saveData()
        self.antColony.closeDeathLog()
        print('Done.')

if __name__ == "__main__":
    print('Starting Simulation')
    game = Game()
    if game.headlessMode:
        game.run_headless()
    else:
        game.run()
