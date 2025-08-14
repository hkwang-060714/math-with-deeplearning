import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = nn.Sequential(
    nn.Linear(2, 128),
    nn.LayerNorm(128),
    nn.GELU(),

    nn.Linear(128, 128),
    nn.LayerNorm(128),
    nn.GELU(),

    nn.Linear(128, 64),
    nn.LayerNorm(64),
    nn.GELU(),

    nn.Linear(64, 1)
).to(device)

model.load_state_dict(torch.load("log_model.pth", map_location=device))
model.eval()

print("对数计算器：log_a(b)")
print("输入底数 a 和真数 b，计算 log_a(b)")
print("输入 a = -1 退出")

import math

with torch.no_grad():
    while True:
        try:
            a = float(input("\n请输入底数 a: "))
            if a == -1:
                print("退出计算")
                break
            b = float(input("请输入真数 b: "))

            if a <= 0 or a == 1:
                print("错误：底数 a 必须 > 0 且 ≠ 1")
                continue
            if b <= 0:
                print("错误：真数 b 必须 > 0")
                continue

            x = torch.tensor([[a, b]], dtype=torch.float32).to(device)
            pred_log = model(x).item()
            true_log = math.log(b) / math.log(a)
            error = abs(pred_log - true_log)

            print(f"\n结果:")
            print(f"   神经网络预测: log_{a:.4f}({b:.4f}) = {pred_log:.6f}")
            print(f"   真实值（math）: log_{a:.4f}({b:.4f}) = {true_log:.6f}")
            print(f"   绝对误差: {error:.2e}")

        except Exception as e:
            print(f"输入错误: {e}")