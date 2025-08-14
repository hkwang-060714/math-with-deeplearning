import torch
import torch.nn as nn

max_product = 1_000_000_000
max_val = 31623
scale_factor = float(max_product)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = nn.Sequential(
    nn.Linear(2, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
).to(device)

model.load_state_dict(torch.load("multiplier_model.pth", map_location=device))
model.eval()

print("乘法计算器（输入 -1 退出）")
with torch.no_grad():
    while True:
        try:
            a = float(input("第一个数: "))
            if a == -1: break
            b = float(input("第二个数: "))

            if a < 1 or b < 1:
                print("请输入正整数！\n")
                continue

            if a >= max_val or b >= max_val:
                print(f"建议输入 < {max_val}，否则结果可能不准\n")

            x = torch.tensor([[a, b]], dtype=torch.float32).to(device)
            x = x / max_val

            pred_norm = model(x)
            result = round(pred_norm.item() * scale_factor)

            true_product = int(a * b)
            print(f"{int(a)} × {int(b)} = {result}")
            print(f"   {'(正确)' if result == true_product else f'(错误，应为 {true_product})'}\n")

        except Exception as e:
            print("输入错误:", e)