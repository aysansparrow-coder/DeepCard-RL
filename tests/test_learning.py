import numpy as np

from agents.dqn_agent import DQNAgent

agent = DQNAgent(
    observation_size=15,
    action_size=6
)

for _ in range(agent.batch_size):

    state = np.random.rand(15)

    next_state = np.random.rand(15)

    action = np.random.randint(6)

    reward = np.random.randn()

    done = False

    agent.remember(
        state,
        action,
        reward,
        next_state,
        done
    )

print("Memory size:", len(agent.memory))
print("Batch size :", agent.batch_size)

loss = agent.learn()

print("Loss:", loss)