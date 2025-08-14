import torch
import torch.nn as nn

max_val = 1_000_000
scale_factor = 2.0 * max_val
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

model.load_state_dict(torch.load("adder_model.pth", map_location=device))
model.eval()

print("输入 -1 退出")
with torch.no_grad():
    while True:
        try:
            a = float(input("第一个数: "))
            if a == -1: break
            b = float(input("第二个数: "))

            x = torch.tensor([[a, b]], dtype=torch.float32).to(device)
            x = x / scale_factor
            pred_norm = model(x)
            result = round(pred_norm.item() * scale_factor)

            print(f"{int(a)} + {int(b)} = {result}")
            print(f"正确{a + b}\n")

        except Exception as e:
            print("输入错误:", e)