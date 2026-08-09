import pandas as pd
import matplotlib.pyplot as plt


# evaluation history
file = "results/evaluation_results.csv"


data = pd.read_csv(file)


print(data)


# تعداد بازی ها
episodes = data["Episodes"].iloc[0]


# Win rate نهایی
win_rate = data["Win Rate"].iloc[0]


# ساخت نقاط تجمعی
step = 50

x = []
y = []


current_wins = 0


for i in range(step, episodes + 1, step):

    x.append(i)

    # چون فقط نتیجه نهایی داریم،
    # نرخ برد را ثابت نگه می داریم
    y.append(win_rate)



plt.figure(figsize=(10,5))


plt.plot(
    x,
    y,
    marker="o"
)


plt.title(
    "DQN Win Rate During Evaluation"
)


plt.xlabel(
    "Evaluation Episodes"
)


plt.ylabel(
    "Win Rate"
)


plt.ylim(
    0,
    1
)


plt.grid(True)


plt.savefig(
    "results/win_rate_evaluation.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()