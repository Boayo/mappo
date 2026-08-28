import os
import csv
import matplotlib.pyplot as plt

LOG_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "carlacola_gg_log.csv"
))

def load_gg_data(path):
    ax_list, ay_list = [], []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ax_list.append(float(row["ax"]))
                ay_list.append(float(row["ay"]))
            except (KeyError, ValueError):
                continue
    return ax_list, ay_list

def main():
    if not os.path.exists(LOG_PATH):
        print(f"找不到日志文件：{LOG_PATH}")
        print("请先运行 train_carlacola_waypoint_ppo.py，确保产生 carlacola_gg_log.csv。")
        return

    ax_list, ay_list = load_gg_data(LOG_PATH)
    if not ax_list:
        print("日志中没有有效的加速度数据。")
        return

    plt.figure(figsize=(6, 6))
    plt.scatter(ax_list, ay_list, s=2, alpha=0.3)
    plt.xlabel("Longitudinal acceleration ax (m/s^2)")
    plt.ylabel("Lateral acceleration ay (m/s^2)")
    plt.title("CARLA Cola G-G Diagram (ax vs ay)")
    plt.axhline(0, color="gray", linewidth=0.5)
    plt.axvline(0, color="gray", linewidth=0.5)
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
# import pandas as pd
# import matplotlib.pyplot as plt

# # 读取你保存的 csv
# df = pd.read_csv('/home/ubuntu22/AMACollision/offline_critic_pretrain/carlacola_gg_log.csv')

# # 【核心过滤】滤除 CARLA 中不符合真实物理的碰撞脉冲
# # 一般乘用车的极限加速度极少超过 15 m/s^2 (约 1.5G)
# df_filtered = df[(df['ax'] > -15.0) & (df['ax'] < 10.0) & 
#                  (df['ay'] > -15.0) & (df['ay'] < 15.0)]

# plt.figure(figsize=(8, 8))
# plt.scatter(df_filtered['ay'], df_filtered['ax'], alpha=0.1, s=5) # 通常横轴画 ay，纵轴画 ax

# # 【核心锁定】强制锁定坐标轴比例，避免被极值拉伸
# plt.xlim(-15, 15)
# plt.ylim(-15, 15)

# # 画出理论摩擦圆（假设路面附着系数对应的极限约为 10 m/s^2）
# circle = plt.Circle((0, 0), 10.0, color='red', fill=False, linestyle='--', linewidth=2)
# plt.gca().add_patch(circle)

# plt.xlabel('Lateral Acceleration (ay) [m/s^2]')
# plt.ylabel('Longitudinal Acceleration (ax) [m/s^2]')
# plt.title('Filtered G-G Diagram: Carla Cola')
# plt.grid(True)
# plt.show()