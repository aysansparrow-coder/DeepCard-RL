import numpy as np

from agents.dqn_agent import DQNAgent


# Observation size
observation_size = 15

# Number of actions
action_size = 6


agent = DQNAgent(
    observation_size=observation_size,
    action_size=action_size
)


print("Policy Network:")
print(agent.policy_network)

print("\nTarget Network:")
print(agent.target_network)


# Dummy observation
observation = np.random.rand(observation_size)

action = agent.select_action(observation)

print("\nSelected action:")
print(action)


print("\nTesting Replay Buffer...")

agent.remember(
    observation,
    action,
    reward=1.0,
    next_state=observation,
    done=False
)

print("Replay Buffer size:")
print(len(agent.memory))


print("\nTesting target network update...")

agent.update_target_network()

print("Done.")


print("\nTesting epsilon decay...")

print("Before:", agent.epsilon)

agent.decay_epsilon()

print("After :", agent.epsilon)