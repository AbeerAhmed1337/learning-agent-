import random

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from game_config import GRID_SIZE
from gameplay import Env


class GridWorldModel(nn.Module):
    """
    Neural Network World Model.
    Input: 4 channels (Walls, Agent, Enemies, Coins) flattened (400) + Action one-hot (4) = 404
    Output: 3 channels (Agent, Enemies, Coins) flattened = 300
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(404, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 300),
            nn.Sigmoid()  # Force outputs to be probabilities between 0 and 1
        )

    def forward(self, x):
        return self.net(x)


def state_to_grid(env):
    """Converts the current Env state into a 4x10x10 tensor."""
    grid = torch.zeros(4, GRID_SIZE, GRID_SIZE)
    # Channel 0: Walls
    for r, c in env.walls:
        grid[0, r, c] = 1.0
    # Channel 1: Agent
    grid[1, env.row, env.col] = 1.0
    # Channel 2: Enemies
    for e in env.enemies:
        grid[2, e["pos"][0], e["pos"][1]] = 1.0
    # Channel 3: Coins
    for r, c in env.coins_remaining:
        grid[3, r, c] = 1.0
    return grid


def action_to_one_hot(action):
    t = torch.zeros(4)
    t[action] = 1.0
    return t


def collect_transitions(level_index, episodes=500):
    """Plays randomly to collect a dataset of (state, action, next_state)."""
    env = Env(level_index)
    dataset = []
    for _ in range(episodes):
        env.reset()
        s_grid = state_to_grid(env)
        done = False
        while not done:
            action = random.randint(0, 3)
            _, _, done, _ = env.step(action)
            s_next_grid = state_to_grid(env)
            dataset.append((s_grid, action, s_next_grid))
            s_grid = s_next_grid
    return dataset


def train_world_model(level_index, episodes=1000, epochs=5, save_path="world_model.pth"):
    if not TORCH_AVAILABLE:
        print("PyTorch not installed. Run: pip install torch")
        return

    print(f"Collecting {episodes} episodes of data...")
    dataset = collect_transitions(level_index, episodes)
    print(f"Collected {len(dataset)} transitions.")

    # Prepare data
    X_state = torch.stack([d[0] for d in dataset]).flatten(1)  # (N, 400)
    X_action = torch.stack([action_to_one_hot(d[1]) for d in dataset])  # (N, 4)
    X = torch.cat([X_state, X_action], dim=1)  # (N, 404)

    # We only train the model to predict dynamic channels (Agent, Enemies, Coins), not static walls
    Y = torch.stack([d[2] for d in dataset])[:, 1:, :, :]  # (N, 3, 10, 10)
    Y = Y.flatten(1)  # (N, 300)

    model = GridWorldModel()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    print("Training World Model...")
    batch_size = 64
    for epoch in range(epochs):
        permutation = torch.randperm(X.size(0))
        epoch_loss = 0.0
        for i in range(0, X.size(0), batch_size):
            indices = permutation[i:i + batch_size]
            batch_x, batch_y = X[indices], Y[indices]

            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss / (X.size(0)/batch_size):.5f}")

    torch.save(model.state_dict(), save_path)
    print(f"Saved world model to {save_path}")


def evaluate_world_model(level_index, model_path, steps=1, num_samples=200):
    if not TORCH_AVAILABLE:
        print("PyTorch not installed. Run: pip install torch")
        return

    model = GridWorldModel()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    env = Env(level_index)
    total_mse = 0.0

    with torch.no_grad():
        for _ in range(num_samples):
            env.reset()
            start_grid = state_to_grid(env)  # (4, 10, 10)
            actions = [random.randint(0, 3) for _ in range(steps)]

            # Get true final state
            for a in actions:
                env.step(a)
            true_final_grid = state_to_grid(env)

            # Get predicted final state (step-by-step imagination)
            current_state = start_grid.clone()
            for a in actions:
                a_tensor = action_to_one_hot(a)
                inp = torch.cat([current_state.flatten(), a_tensor]).unsqueeze(0)  # (1, 404)
                pred_dynamic = model(inp).reshape(3, GRID_SIZE, GRID_SIZE)  # (3, 10, 10)

                # Reconstruct full grid: static walls (channel 0) + predicted dynamics
                static_walls = current_state[0:1, :, :]
                current_state = torch.cat([static_walls, pred_dynamic], dim=0)

            # Only compare the dynamic parts (Agent, Enemies, Coins)
            mse = torch.mean((current_state[1:, :, :] - true_final_grid[1:, :, :]) ** 2).item()
            total_mse += mse

    print(f"\n=== World Model Evaluation (Level {level_index}) ===")
    print(f"Lookahead steps: {steps}")
    print(f"Samples:         {num_samples}")
    print(f"MSE (dynamics):  {total_mse / num_samples:.5f}")