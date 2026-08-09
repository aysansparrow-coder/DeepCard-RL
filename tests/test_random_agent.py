from agents.random_agent import RandomAgent


agent = RandomAgent(
    action_space_size=6
)


print("Testing Random Agent")

for i in range(10):

    action = agent.select_action(None)

    print(
        f"Step {i+1}: Action = {action}"
    )