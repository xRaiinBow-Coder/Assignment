import pygame
import math
import random
import heapq
import time
import matplotlib.pyplot as plt
import numpy as np


ScreenWidth, ScreenHeight = 1000, 800
PanelWidth = 200
GridSize = 50
TWidth = ScreenWidth + PanelWidth
Rows = ScreenHeight // GridSize
Cols = ScreenWidth // GridSize
RobotRadius = 8 

#colours used throughout the simulation
Green = (0, 200, 0)
Blue = (50, 150, 255)
Yellow = (255, 200, 0)
Orange = (255, 120, 0)
WHite = (255, 255, 255)
DGreen = (0, 150, 0)
Gray = (100, 100, 100)
Red = (255, 0, 0)



class PID:
    #Stores previous errors
    #Stores previous errors
    #Stores cumulatice errors
    def __init__(self, kp=1.0, ki=1.0, kd=0.5):
        self.kp = kp 
        self.ki = ki 
        self.kd = kd 
        self.prev_error = 0 
        self.integral = 0  

    #Calculates the current error
    #error over time
    #produces the control output by combining all the terms
    def compute(self, target, actual, dt):
        error = target - actual 
        self.integral += error * dt 
        derivative = (error - self.prev_error) / dt if dt > 0 else 0 
        output = self.kp * error + self.ki * self.integral + self.kd * derivative 
        self.prev_error = error
        return output, error

#gets the robots posistion in the grid and coverts it to pixel coordinates
class Robot:
    def __init__(self, col, row, theta=0.0):
        self.col = col
        self.row = row
        self.theta = theta
        self.x = col * GridSize + GridSize // 2
        self.y = row * GridSize + GridSize // 2
        self.v = 0.0
        self.omega = 0.0

#heuristic function estimes the cost, from current node to the new node. 
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def a_star(start, goal, obstacleCells=set()):
    openSet = []
    heapq.heappush(openSet, (0, start))
    cameFrom = {}
   
    CostSoFar = {start: 0}  #stores the cost from the start node
    TotalEstimatedCost = {start: heuristic(start, goal)}

    while openSet:
        _, current = heapq.heappop(openSet)  #selects the node with the lowest estimated cost
        if current == goal:
            path = []
            while current in cameFrom:
                path.append(current)
                current = cameFrom[current]
            path.append(start)
            path.reverse()
            return path
        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:  #exploring all possible cells - up, down, left and right and ensures within boundries 
            neighbor = (current[0] + dx, current[1] + dy)
            if 0 <= neighbor[0] < Cols and 0 <= neighbor[1] < Rows:
                if neighbor in obstacleCells: #skips over the obstacles
                    continue
                tentative_g = CostSoFar[current] + 1 #tentative cost calculation 
                if tentative_g < CostSoFar.get(neighbor, float('inf')): #records if the neighbor is cheaper
                    cameFrom[neighbor] = current
                    CostSoFar[neighbor] = tentative_g
                    TotalEstimatedCost[neighbor] = tentative_g + heuristic(neighbor, goal)
                    heapq.heappush(openSet, (TotalEstimatedCost[neighbor], neighbor))
    return []

def draw_grid(screen):
    for x in range(0, ScreenWidth, GridSize):
        pygame.draw.line(screen, (60, 60, 60), (x, 0), (x, ScreenHeight)) #draws vertical lines
    for y in range(0, ScreenHeight, GridSize):
        pygame.draw.line(screen, (60, 60, 60), (0, y), (ScreenWidth, y)) #draws horizontal lines

def obstacles(count=20, start=None, goal=None):
    obstacle = set()
    while len(obstacle) < count:
        c = random.randint(0, Cols - 1) #choosing a cell randomly to place obstacle
        r = random.randint(0, Rows - 1)
        if (c, r) != start and (c, r) != goal: # It cannot place obstacles on the start or end
            obstacle.add((c, r))
    return obstacle

def cellCheckPoints(col, row):
    return (col * GridSize + GridSize // 2, row * GridSize + GridSize // 2)

def plottingPID(pidAngularVelocity, pidLinearVelocity):
    time = np.linspace(0, 10, 1000)

    yP = 1 - np.exp(-0.4 * time)  #responses for P, PI and PID 
    yPi = 1 - np.exp(-0.2 * time)     
    yPid = 1 - np.exp(-0.6 * time)   

    plt.figure(figsize=(10, 6))
    plt.plot(time, yP, color='b', linewidth=1.5, label='P Controller') #plotting the responses 
    plt.plot(time, yPi, color='g', linewidth=1.5, label='PI Controller')
    plt.plot(time, yPid, color='m', linewidth=1.5, label='PID Controller')
    plt.title("P, PI, and PID Controllers")
    plt.xlabel("Times")
    plt.ylabel("Response")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


    
def Sim():
    pygame.init()
    screen = pygame.display.set_mode((TWidth, ScreenHeight))
    pygame.display.set_caption("2D Robot Simulator")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 28)
    
    #accessing the PID class 
    pidAngularVelocity = PID(kp=2.2, ki=0.06, kd=0.8) 
    pidLinearVelocity = PID(kp=3.5, ki=0.2, kd=0.5)

    #randomly placing columns, rows, goal, robot
    def randomGame():
        startCol = random.randint(0, Cols - 1) 
        startRow = random.randint(0, Rows - 1)
        goalCol = random.randint(0, Cols - 1)
        goalRow = random.randint(0, Rows - 1)
        rand_theta = random.uniform(0, 2 * math.pi)
        robot = Robot(startCol, startRow, rand_theta)
        return robot, (goalCol, goalRow)

    robot, goal = randomGame() 
    obstacleCells = obstacles(count=50, start=(robot.col, robot.row), goal=goal)
    path = a_star((robot.col, robot.row), goal, obstacleCells)

    if path:
        pathLengthC = len(path) - 1
    else:
        pathLengthC = 0

    visitedCells = set()
    targetIndex = 0
    finished = False
    CTEList = []
    startTime = time.time()
    endTime = startTime

    def drawPanel(screen, font, pathLengthC, finished, startTime, endTime, CTEList, path, targetIndex): #creating a side panel for statistics
        pygame.draw.rect(screen, (30, 30, 30), (ScreenWidth, 0, PanelWidth, ScreenHeight))
        textColour = (WHite)
        y = 20

        def drawLine(text, colour=textColour):
            nonlocal y
            label = font.render(text, True, colour)
            screen.blit(label, (ScreenWidth + 20, y))
            y += 35

        drawLine("Sim Stats") 
        drawLine(f"Path length: {pathLengthC}")
        if path:
            drawLine(f"Target: {targetIndex+1}/{len(path)}")

        elapsed = endTime - startTime
        drawLine(f"Time: {elapsed:.1f}s")

        if CTEList:
            avgCTE = sum(CTEList) / len(CTEList)
            maxCTE = max(CTEList)
            drawLine(f"Avg CTE: {avgCTE:.1f}")
            drawLine(f"Max CTE: {maxCTE:.1f}")

        if finished:
            drawLine("Finished", (Green))

    plotShown = False
    while True: 
        dt = clock.tick(60) / 1000.0 #dt = delta time
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.quit()
                return
            
        screen.fill(Gray)    
        draw_grid(screen)

        #obstacles being drawed
        for c, r in obstacleCells:
            x, y = cellCheckPoints(c, r)
            pygame.draw.rect(screen, WHite, (x - GridSize // 2, y - GridSize // 2, GridSize, GridSize))

        #visited cells being drawed
        for c, r in visitedCells:
            x, y = cellCheckPoints(c, r)
            pygame.draw.rect(screen, DGreen, (x - GridSize // 2, y - GridSize // 2, GridSize, GridSize))
        
        #final path being drawed
        if finished and path:
            checkPoints = [cellCheckPoints(c, r) for (c, r) in path]
            pygame.draw.lines(screen, Yellow, False, checkPoints, 3)
            for p in checkPoints:
                pygame.draw.circle(screen, Orange, p, 4)
        
        #robot moving along the path
        if path and not finished and targetIndex < len(path):
            targetX, targetY =cellCheckPoints(*path[targetIndex])
            dx = targetX - robot.x 
            dy = targetY - robot.y
            distance = math.hypot(dx, dy) #dx and dy = distance
            CTEList.append(distance)

            target_angle = math.atan2(dy, dx)
            angle_diff = (target_angle - robot.theta + math.pi) % (2 * math.pi) - math.pi

            #PID commands for angular and linear velocity
            turnCmd, _ = pidAngularVelocity.compute(0, -angle_diff, dt) 
            speedCmd, _ = pidLinearVelocity.compute(distance, 0, dt)

            # rotate if misaligned
            if abs(angle_diff) > 0.1:
                robot.v = 0
                robot.omega = max(min(turnCmd, 3.0), -3.0)
                robot.theta += robot.omega * dt
            else: #forward 
                robot.v = min(speedCmd, 80)
                robot.x += math.cos(robot.theta) * robot.v * dt
                robot.y += math.sin(robot.theta) * robot.v * dt

            currentCell = (int(robot.x) // GridSize, int(robot.y) // GridSize) #visited cells being updated as the robot progresses
            visitedCells.add(currentCell)

            if distance < 10:
                targetIndex += 1
                if targetIndex >= len(path):
                    finished = True
                    endTime = time.time()

        #robot
        pygame.draw.circle(screen, Yellow, (int(robot.x), int(robot.y)), RobotRadius)
        hx = robot.x + math.cos(robot.theta) * 20
        hy = robot.y + math.sin(robot.theta) * 20
        pygame.draw.line(screen, Yellow, (int(robot.x), int(robot.y)), (int(hx), int(hy)), 2)

        # goal
        gx, gy = cellCheckPoints(*goal)
        pygame.draw.circle(screen, (255, 0, 0), (gx, gy), 10)

        #info panel
        drawPanel(screen, font, pathLengthC, finished, startTime, endTime, CTEList, path, targetIndex)
        pygame.display.flip()
        
        #show PID upon completion
        if finished and not plotShown:
                plottingPID(pidAngularVelocity, pidLinearVelocity)
                plotShown = True
        #draw the final path with checkpoints
        if finished:
            checkPoints = [cellCheckPoints(c, r) for (c, r) in path]
            pygame.draw.lines(screen, Yellow, False, checkPoints, 3)
            for p in checkPoints:
                pygame.draw.circle(screen, Orange, p, 4)
Sim()
