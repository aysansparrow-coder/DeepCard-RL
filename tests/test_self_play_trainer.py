"""
Test SelfPlayTrainer
"""


from training.self_play_trainer import SelfPlayTrainer



print(
    "===== Self Play Trainer Test ====="
)



trainer = SelfPlayTrainer(
    dataset="motorcycle",
    episodes=50,
    opponent_update_frequency=10
)



print("\nAgent:")
print(trainer.agent)



print("\nOpponent:")
print(trainer.opponent)



print("\nInitial buffer:")
print(
    len(trainer.agent.memory)
)



print("\nStarting training...\n")



result = trainer.train()



print(
    "\n===== Training Finished ====="
)



print(
    "Episodes:",
    len(result["rewards"])
)



print(
    "Final buffer:",
    len(trainer.agent.memory)
)



print(
    "Final epsilon:",
    trainer.agent.epsilon
)



print(
    "Mean reward:",
    sum(result["rewards"])
    /
    len(result["rewards"])
)



assert len(result["rewards"]) == 50


assert len(trainer.agent.memory) > 0



print(
    "\nSelfPlayTrainer test passed."
)