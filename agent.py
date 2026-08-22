import random
from collections import deque
import heapq


# agent.py
class GreedyGridAgent:
    """A simple agent that tries to move around systematically to clear the grid."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        # If standing directly on food, or just wander / move towards coordinates
        pos = percept['agent_pos']
        # Simple heuristic or fallback random sweep
        return random.choice(self.actions_pool)


class SimpleReflexAgent:
    """
    A simple reflex agent.
    It uses only current IF-THEN conditions and stores no history.
    """

    def sense_and_act(self, percept: dict) -> str:
        if percept["food_here"]:
            return "Up"

        if percept["wall_ahead"]:
            return "Left"

        return "Up"


class ModelBasedAgent:
    """
    A model-based reflex agent that stores recent percepts and actions.
    It uses memory to avoid selecting the same unsuccessful action repeatedly.
    """

    def __init__(self):
        self.last_action = None
        self.last_percept = None
        self.failed_actions = set()


    def sense_and_act(self, percept: dict) -> str:
        possible_actions = ["Up", "Right", "Down", "Left"]

        # Update internal state using the previous action and current sensor result
        if (
            self.last_action is not None
            and percept["wall_ahead"]
        ):
            self.failed_actions.add(self.last_action)


        # Food is collected automatically by the environment.
        # The agent still needs to select a movement action.
        if percept["food_here"]:
            action = self._choose_untried_action(possible_actions)

        elif percept["wall_ahead"]:
            action = self._choose_untried_action(possible_actions)

        else:
            # Continue the previous direction when it appears safe
            if (
                self.last_action is not None
                and self.last_action not in self.failed_actions
            ):
                action = self.last_action
            else:
                action = self._choose_untried_action(possible_actions)

        # Store information for the next decision
        self.last_percept = dict(percept)
        self.last_action = action

        return action

    def _choose_untried_action(self, actions: list[str]) -> str:
        for action in actions:
            if action not in self.failed_actions:
                return action

        # All actions were previously marked as failed
        self.failed_actions.clear()
        return actions[0]



class SearchAgent:
    """
    A goal-based planning agent that uses uninformed search algorithms
    to find a path from the current position to a food pellet.
    """

    def __init__(self):
        self.plan = []
        self.active_algo = "BFS"  # Change to "DFS" or "UCS" to compare

    def sense_and_act(self, percept: dict) -> str:
        # If a plan already exists, execute the next action
        if self.plan:
            return self.plan.pop(0)

        start_pos = tuple(percept["agent_pos"])
        grid_size = percept["grid_size"]
        walls = percept["walls"]
        all_food = percept["all_food"]

        # If there is no food left, just stop moving safely
        if not all_food:
            return "Up"

        # Find the closest food using Manhattan distance
        goal_pos = min(
            [tuple(food) for food in all_food],
            key=lambda food: abs(food[0] - start_pos[0]) + abs(food[1] - start_pos[1])
        )

        # Choose search algorithm
        if self.active_algo == "BFS":
            self.plan = self.bfs_search(start_pos, goal_pos, walls, grid_size)
        elif self.active_algo == "DFS":
            self.plan = self.dfs_search(start_pos, goal_pos, walls, grid_size)
        elif self.active_algo == "UCS":
            self.plan = self.ucs_search(start_pos, goal_pos, walls, grid_size)
        else:
            self.plan = self.bfs_search(start_pos, goal_pos, walls, grid_size)

        # If no path is found, choose a safe fallback action
        if not self.plan:
            return "Up"

        return self.plan.pop(0)

    def get_neighbors(self, position, walls, grid_size):
        x, y = position
        width, height = grid_size
        walls = set(tuple(wall) for wall in walls)

        moves = [
            ("Up", (x, y + 1)),
            ("Right", (x + 1, y)),
            ("Down", (x, y - 1)),
            ("Left", (x - 1, y))
        ]

        valid_neighbors = []

        for action, next_pos in moves:
            nx, ny = next_pos

            inside_grid = 0 <= nx < width and 0 <= ny < height
            not_wall = next_pos not in walls

            if inside_grid and not_wall:
                valid_neighbors.append((action, next_pos))

        return valid_neighbors

    def bfs_search(self, start_pos, goal_pos, walls, grid_size):
        """
        Breadth-First Search.
        Uses FIFO queue.
        Guaranteed shortest path when all actions have equal cost.
        """
        start_pos = tuple(start_pos)
        goal_pos = tuple(goal_pos)

        frontier = deque()
        frontier.append((start_pos, []))

        reached = set()
        reached.add(start_pos)

        while frontier:
            current_pos, path = frontier.popleft()

            if current_pos == goal_pos:
                return path

            for action, next_pos in self.get_neighbors(current_pos, walls, grid_size):
                if next_pos not in reached:
                    reached.add(next_pos)
                    frontier.append((next_pos, path + [action]))

        return []

    def dfs_search(self, start_pos, goal_pos, walls, grid_size):
        """
        Depth-First Search.
        Uses LIFO stack.
        May find a path, but not guaranteed shortest.
        """
        start_pos = tuple(start_pos)
        goal_pos = tuple(goal_pos)

        frontier = []
        frontier.append((start_pos, []))

        reached = set()
        reached.add(start_pos)

        while frontier:
            current_pos, path = frontier.pop()

            if current_pos == goal_pos:
                return path

            for action, next_pos in self.get_neighbors(current_pos, walls, grid_size):
                if next_pos not in reached:
                    reached.add(next_pos)
                    frontier.append((next_pos, path + [action]))

        return []

    def ucs_search(self, start_pos, goal_pos, walls, grid_size):
        """
        Uniform-Cost Search.
        Uses priority queue ordered by total path cost.
        Since each movement costs 1, UCS behaves like BFS in this grid.
        """
        start_pos = tuple(start_pos)
        goal_pos = tuple(goal_pos)

        frontier = []
        heapq.heappush(frontier, (0, start_pos, []))

        reached = set()
        reached.add(start_pos)

        while frontier:
            cost, current_pos, path = heapq.heappop(frontier)

            if current_pos == goal_pos:
                return path

            for action, next_pos in self.get_neighbors(current_pos, walls, grid_size):
                if next_pos not in reached:
                    reached.add(next_pos)
                    new_cost = cost + 1
                    heapq.heappush(frontier, (new_cost, next_pos, path + [action]))

        return []