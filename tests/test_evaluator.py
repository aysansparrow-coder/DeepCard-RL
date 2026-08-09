from evaluation.evaluator import Evaluator


evaluator = Evaluator(
    model_path="models/dqn_final.pt",
    episodes=10
)


results = evaluator.evaluate()


print("Evaluation finished")

print(results)