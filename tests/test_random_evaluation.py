from evaluation.evaluator import Evaluator

evaluator = Evaluator(
    agent_type="random"
)


result = evaluator.evaluate()


print(result)