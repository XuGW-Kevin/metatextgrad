import dspy
import os
from textgrad.tasks.dspy import DSPyDataset

def main(dataset_name: str, demos: int):
    gpt4o_mini = dspy.LM('openai/gpt-4o-mini', max_tokens=2000)
    gpt4o = dspy.LM('openai/gpt-4o', max_tokens=2000)
    dspy.configure(lm=gpt4o_mini)  # we'll use gpt-4o-mini as the default LM, unless otherwise specified

    dataset = DSPyDataset(dataset_name=dataset_name, evaluation_api="gpt-4o")

    module = dspy.ChainOfThought("question -> answer")

    THREADS = 24
    kwargs = dict(num_threads=THREADS, display_progress=True, display_table=5)
    test_evaluate = dspy.Evaluate(devset=dataset.test, metric=dataset.metric, **kwargs)
    test_evaluate(module)

    kwargs = dict(num_threads=THREADS, teacher_settings=dict(lm=gpt4o), prompt_model=gpt4o_mini, auto="medium")
    optimizer = dspy.MIPROv2(metric=dataset.metric, **kwargs)

    kwargs = dict(requires_permission_to_run=False, max_bootstrapped_demos=demos, max_labeled_demos=demos)
    optimized_module = optimizer.compile(module, trainset=dataset.train, valset=dataset.dev,**kwargs)

    kwargs = dict(num_threads=THREADS, display_progress=True, display_table=5)
    test_evaluate = dspy.Evaluate(devset=dataset.test, metric=dataset.metric, **kwargs)
    test_evaluate(optimized_module)

    # make the folder if it doesn't exist
    os.makedirs("./dspy_program", exist_ok=True)
    optimized_module.save(f"./dspy_program/{dataset_name}_MIPROv2_{demos}_demos", save_program=True)

if __name__ == "__main__":
    # input args dataset_name and demos
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, help="The dataset name to use for the optimization.")
    parser.add_argument("--demos", type=int, default=8, help="The number of demos to use for the optimization.")
    args = parser.parse_args()
    
    main(args.dataset_name, args.demos)