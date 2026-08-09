from evaluation.evaluator import Evaluator


evaluator = Evaluator(
    agent_type="heuristic",
    dataset="airplane",
    episodes=100
)


results = evaluator.evaluate()

print(results)