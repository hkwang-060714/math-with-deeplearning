import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

np.random.seed(42)
torch.manual_seed(42)

a_min, a_max = 1.1, 100.0      # 底数 a > 1
b_min, b_max = 0.1, 1000.0     # 真数 b > 0
train_size = 120_000
test_size = 15_000

def generate_data(size):
    a = np.random.uniform(a_min, a_max, (size, 1))
    b = np.random.uniform(b_min, b_max, (size, 1))
    y = np.log(b) / np.log(a)
    return a, b, y

a_train, b_train, y_train = generate_data(train_size)
a_test,  b_test,  y_test  = generate_data(test_size)

special_cases = np.array([
    [2.0, 4.0],
    [2.0, 8.0],
    [10.0, 100.0],
    [10.0, 1000.0],
    [np.e, np.e],
    [np.e, 1.0],
    [4.0, 2.0],
    [9.0, 3.0],
    [2.0, 1.0],
    [3.0, 81.0],
    [5.0, 25.0],
    [1.5, 1.5],
])

a_s = special_cases[:, 0:1]
b_s = special_cases[:, 1:2]
y_s = np.log(b_s) / np.log(a_s)

a_train = np.vstack([a_train, a_s])
b_train = np.vstack([b_train, b_s])
y_train = np.vstack([y_train, y_s])

x_train = np.hstack([a_train, b_train])
x_test = np.hstack([a_test, b_test])

x_train = torch.tensor(x_train, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train, dtype=torch.float32).to(device)
x_test = torch.tensor(x_test, dtype=torch.float32).to(device)
y_test = torch.tensor(y_test, dtype=torch.float32).to(device)

print(f"训练样本数: {len(x_train)}, 测试样本数: {len(x_test)}")

model = nn.Sequential(
    nn.Linear(2, 128),
    nn.LayerNorm(128),
    nn.GELU(),        # 比 ReLU 更光滑，适合数学函数

    nn.Linear(128, 128),
    nn.LayerNorm(128),
    nn.GELU(),

    nn.Linear(128, 64),
    nn.LayerNorm(64),
    nn.GELU(),

    nn.Linear(64, 1)
).to(device)

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

model.apply(init_weights)

criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=400, eta_min=1e-6)

epochs = 3000
best_mae = float('inf')

print("开始训练 log_a(b) 模型...")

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
        mae = torch.mean(torch.abs(pred - y_test)).item()

        if mae < best_mae:
            best_mae = mae
            torch.save(model.state_dict(), "log_model.pth")

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1:3d} | Loss: {loss.item():.6f} | MAE: {mae:.8f} | Best MAE: {best_mae:.8f}")

print(f"训练完成，最佳 MAE: {best_mae:.8f}")
print(f"模型已保存为: log_model.pth")