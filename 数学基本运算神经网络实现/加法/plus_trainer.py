import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

max_val = 1_000_000
train_size = 80_000
test_size = 5_000
scale_factor = 2.0 * max_val
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

np.random.seed(42)

a_train = np.random.randint(0, max_val, size=(train_size, 1))
b_train = np.random.randint(0, max_val, size=(train_size, 1))
y_train = a_train + b_train

special_cases = np.array([
    [0, 0], [1, 1], [2, 3], [3, 2],
    [max_val-1, max_val-1], [max_val//2, max_val//2],
    [1, max_val-1], [max_val-1, 1], [0, max_val-1]
])
a_s = special_cases[:, 0:1]
b_s = special_cases[:, 1:2]
y_s = a_s + b_s

a_train = np.vstack([a_train, a_s])
b_train = np.vstack([b_train, b_s])
y_train = np.vstack([y_train, y_s])

x_train = np.hstack([a_train, b_train]) / scale_factor
y_train = y_train / scale_factor

a_test = np.random.randint(0, max_val, size=(test_size, 1))
b_test = np.random.randint(0, max_val, size=(test_size, 1))
y_test = a_test + b_test
x_test = np.hstack([a_test, b_test]) / scale_factor
y_test = y_test / scale_factor

x_train = torch.tensor(x_train, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train, dtype=torch.float32).to(device)
x_test = torch.tensor(x_test, dtype=torch.float32).to(device)
y_test = torch.tensor(y_test, dtype=torch.float32).to(device)

model = nn.Sequential(
    nn.Linear(2, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
).to(device)

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        nn.init.constant_(m.bias, 0)
model.apply(init_weights)

criterion = nn.SmoothL1Loss(beta=1e-5)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300, eta_min=1e-6)

epochs = 5000
best_mae = float('inf')

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    out = model(x_train)
    loss = criterion(out, y_train)
    loss.backward()
    optimizer.step()
    scheduler.step()

    model.eval()
    with torch.no_grad():
        pred = model(x_test)
        test_loss = criterion(pred, y_test)
        mae = torch.mean(torch.abs(pred * scale_factor - y_test * scale_factor))

        if mae < best_mae:
            best_mae = mae
            torch.save(model.state_dict(), "adder_model.pth")

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1:3d} | "
              f"Loss: {loss.item():.2e} | "
              f"Test MAE: {mae.item():.6f} | "
              f"Best MAE: {best_mae.item():.6f}")

print(f"训练完成，最佳 MAE: {best_mae:.6f}")