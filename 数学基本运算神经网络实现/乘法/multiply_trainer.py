import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# -------------------------------
# 1. 参数设置
# -------------------------------
max_product = 1_000_000_000  # 十亿
max_val = 31623              # sqrt(1e9) ≈ 31622.77 → 取整
train_size = 80_000
test_size = 5_000
scale_factor = float(max_product)  # 归一化因子：输出范围 [0, 1e9] → [0, 1]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -------------------------------
# 2. 数据生成（a * b < 1e9）
# -------------------------------
np.random.seed(42)

# 随机采样 a, b ∈ [1, max_val)，确保 a*b 不溢出
a_train = np.random.randint(1, max_val, size=(train_size, 1))
b_train = np.random.randint(1, max_val, size=(train_size, 1))
products = a_train * b_train

# 过滤掉超过 1e9 的（理论上不会，但保险）
mask = (products <= max_product).flatten()
a_train = a_train[mask][:train_size]
b_train = b_train[mask][:train_size]
products = (a_train * b_train)

# 特殊样本（关键边界 + 小值 + 极端）
special_cases = np.array([
    [1, 1], [1, 2], [2, 1], [2, 2],
    [1, 100], [100, 1], [1000, 1000],  # 1e6
    [31622, 31622],  # ≈ 999,950,884
    [31622, 1], [1, 31622],
    [10000, 10000],  # 1e8
    [30000, 30000],  # 9e8
])
a_s = special_cases[:, 0:1]
b_s = special_cases[:, 1:2]
p_s = a_s * b_s

a_train = np.vstack([a_train, a_s])
b_train = np.vstack([b_train, b_s])
products = np.vstack([products, p_s])

x_train = np.hstack([a_train, b_train]) / max_val        # 输入: [0, 1]
y_train = products / scale_factor                        # 输出: [0, 1]

a_test = np.random.randint(1, max_val, size=(test_size, 1))
b_test = np.random.randint(1, max_val, size=(test_size, 1))
p_test = a_test * b_test
mask_test = (p_test <= max_product).flatten()
a_test, b_test, p_test = a_test[mask_test], b_test[mask_test], p_test[mask_test]

x_test = np.hstack([a_test, b_test]) / max_val
y_test = p_test / scale_factor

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
        mae = torch.mean(torch.abs(pred * scale_factor - y_test * scale_factor))  # 反归一化 MAE

        if mae < best_mae:
            best_mae = mae
            torch.save(model.state_dict(), "multiplier_model.pth")

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1:3d} | Loss: {loss.item():.2e} | MAE: {mae.item():.6f}")

print(f"训练完成，最佳 MAE: {best_mae:.6f}")