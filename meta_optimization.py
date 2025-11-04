import textgrad
from textgrad.optimizer.optimizer import TextualGradientDescent, PipelineOptimizer, MetaOptimizer
import argparse
import os

parser = argparse.ArgumentParser(description="Optimize a prompt for a task.")
parser.add_argument("--task", type=str, default="MMLUs", help="The task to evaluate the model on.")
parser.add_argument("--engine", type=str, default="claude", help="The engine to use for optimization.")
parser.add_argument("--run_structure_optimization", action="store_true", default=False, help="Whether to run structure optimization or not.")

args = parser.parse_args()

engine_list = {
    "openai": "o1",
    "claude": "claude-3-5-sonnet-20241022",
    "google": "gemini-2.5-pro-exp-03-25"
}

meta_optimizer = MetaOptimizer(engine=engine_list[args.engine], epoch=2)
optimized_optimizer_class = meta_optimizer.optimize(args.task, [TextualGradientDescent, PipelineOptimizer], run_structure_optimization=args.run_structure_optimization)

os.makedirs(f"./models/{args.task}", exist_ok=True)
with open(f"./models/{args.task}/meta_optimizer.py", "w") as f:
    f.write(optimized_optimizer_class.__source__)