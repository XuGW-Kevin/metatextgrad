import argparse
import concurrent
import datetime
import os
from textgrad.model import Pipeline
from dotenv import load_dotenv
load_dotenv(override=True)

from typing import Union
from textgrad.engine import EngineLM
from tqdm import tqdm
import textgrad
import textgrad as tg
from textgrad.tasks import load_task
from textgrad import Variable
import numpy as np
import random
from textgrad.autograd.algebra import Aggregate, Extend, Split, Extract
import re 
import traceback

optimizer_map = {
    "TGD": tg.TextualGradientDescent,
    "PipelineOptimizer": tg.PipelineOptimizer
}

def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)

def config():
    parser = argparse.ArgumentParser(description="Optimize a prompt for a task.")
    parser.add_argument("--task", type=str, default="BBH_word_sorting", help="The task to evaluate the model on.")
    parser.add_argument("--evaluation_engine", type=str, default="gpt-4o", help="The API to use for evaluation.")
    parser.add_argument("--optimizer_engine", type=str, default="gpt-4o", help="The API to use for evaluation.")
    parser.add_argument("--test_engine", type=str, default="gpt-4o-mini", help="The API to use for evaluation.")
    parser.add_argument("--batch_size", type=int, default=3, help="The batch size to use for training.")
    parser.add_argument("--max_epochs", type=int, default=1, help="The maximum number of epochs to train for.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_validation", action="store_true",  default=True, help="Whether to run validation or not.")
    parser.add_argument("--do_not_run_larger_model", action="store_true", default=True, help="Whether to run the larger model or not.")
    parser.add_argument("--num_threads", type=int, default=128, help="The number of threads to use for evaluation.")
    parser.add_argument("--optimizer", type=str, default="TGD", help="The optimizer to use for training.")
    return parser.parse_args()

args = config()

time_stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
os.makedirs(f"./models/{args.task}_{args.evaluation_engine}_{args.test_engine}_{time_stamp}", exist_ok=True)

set_seed(args.seed)
llm_api_eval = tg.get_engine(engine_name=args.evaluation_engine)
llm_api_optimizer = tg.get_engine(engine_name=args.optimizer_engine if args.optimizer != "PipelineOptimizer" else "claude-3-5-sonnet-latest")
llm_api_test = tg.get_engine(engine_name=args.test_engine)
tg.set_backward_engine(llm_api_eval, override=True)

# Load the data and the evaluation function
train_set, val_set, test_set, eval_fn = load_task(args.task, evaluation_api=llm_api_eval)
print("Train/Val/Test Set Lengths: ", len(train_set), len(val_set), len(test_set))
STARTING_SYSTEM_PROMPT = train_set.get_task_description()

train_loader = tg.tasks.DataLoader(train_set, batch_size=args.batch_size, shuffle=True)

class SimplePipeline(Pipeline):
        task_description = STARTING_SYSTEM_PROMPT
        
        def __init__(self, engine: Union[EngineLM, str] = None, path=None):
            super().__init__(engine=engine, path=path)
            if not path:
                self.executer = textgrad.BlackboxLLM(
                    self.engine,
                    textgrad.Variable(
                        self.task_description,
                        requires_grad=True,
                        role_description="prompt for the executer, which aims to solve the task" # role_description is a required argument
                    )
                )

        def forward(self, question: Variable) -> Variable:
            return self.executer(question) 

def eval_sample(item, eval_fn, model):
    x, y = item
    x = tg.Variable(x, requires_grad=False, role_description="query to the language model")
    y = tg.Variable(y, requires_grad=False, role_description="correct answer for the query")
    response = model(x)
    try:
        eval_output_variable = eval_fn(inputs=dict(prediction=response, ground_truth_answer=y))
        return int(eval_output_variable.value)
    except:
        try:
            eval_output_variable = eval_fn([x, y, response])
            eval_output_parsed = eval_fn.parse_output(eval_output_variable)
            return int(eval_output_parsed)
        except:
            print("Warning! Failed to evaluate the sample.")
            return 0

def eval_sample_multiple_times(sample, eval_fn, model, num_evals=5):
    results = [eval_sample(sample, eval_fn, model) for _ in range(num_evals)]
    return np.mean(results)

def eval_dataset(test_set, eval_fn, model, max_samples: int = None, num_evals: int = 5):
    if max_samples is None:
        max_samples = len(test_set)
    accuracy_list = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_threads) as executor:
        futures = []
        for _, sample in enumerate(test_set):
            future = executor.submit(eval_sample_multiple_times, sample, eval_fn, model, num_evals)
            futures.append(future)
            if len(futures) >= max_samples:
                break
        tqdm_loader = tqdm(concurrent.futures.as_completed(futures), total=len(futures), position=0)
        for future in tqdm_loader:
            acc_item = future.result()
            accuracy_list.append(acc_item)
            tqdm_loader.set_description(f"Accuracy: {np.mean(accuracy_list)}")
    return accuracy_list 

def run_validation_revert(results, pipeline, optimizer, val_fn, val_set, max_samples):
    val_performance = np.mean(eval_dataset(val_set, eval_fn, pipeline, max_samples, num_evals=1))
    previous_performance = np.mean(results["validation_acc"][-1])
    print("val_performance: ", val_performance)
    print("previous_performance: ", previous_performance)
    
    if val_performance < previous_performance:
        optimizer.revert(revert=True)
        val_performance = previous_performance
    else:
        optimizer.revert(revert=False)

    results["validation_acc"].append(val_performance)


# Testing the 0-shot performance of the evaluation engine
system_prompt = tg.Variable(STARTING_SYSTEM_PROMPT, 
                            requires_grad=True, 
                            role_description="system prompt to the language model")
model_evaluation = tg.BlackboxLLM(llm_api_eval, system_prompt)

if not args.do_not_run_larger_model:
    reference = np.mean(eval_dataset(test_set, eval_fn, model_evaluation))


pipeline =  SimplePipeline(llm_api_test)

optimizer = optimizer_map[args.optimizer](engine=llm_api_optimizer, pipeline=pipeline)
max_samples = None

results = {"test_acc": [], "validation_acc": []}
results["test_acc"].append(eval_dataset(test_set, eval_fn, pipeline, max_samples))
results["validation_acc"].append(eval_dataset(val_set, eval_fn, pipeline, max_samples))

for epoch in range(args.max_epochs):
    for steps, (batch_x, batch_y) in enumerate((pbar := tqdm(train_loader, position=0))):
        print(f"start step {steps}")
        pbar.set_description(f"Training step {steps}. Epoch {epoch}")
        try:
            optimizer.zero_grad()
            losses = []
            for (x, y) in zip(batch_x, batch_y):
                x = tg.Variable(x, requires_grad=False, role_description="query to the language model")
                y = tg.Variable(y, requires_grad=False, role_description="correct answer for the query")
                response = pipeline(x)
                try:
                    eval_output_variable = eval_fn(inputs=dict(prediction=response, ground_truth_answer=y))
                except:
                    eval_output_variable = eval_fn([x, y, response])
                losses.append(eval_output_variable)
            total_loss = tg.sum(losses)
            total_loss.backward()
            optimizer.step()
            pipeline = optimizer.pipeline
            pipeline_code = optimizer.get_pipeline_code()
            with open(f"./models/{args.task}_{args.evaluation_engine}_{args.test_engine}_{time_stamp}/pipeline_code_{epoch}_{steps}.py", "w") as f:
                f.write(pipeline_code)
            pipeline.save(f"./models/{args.task}_{args.evaluation_engine}_{args.test_engine}_{time_stamp}/model_{epoch}_{steps}.tg")
            if args.run_validation:
                run_validation_revert(results, pipeline, optimizer, eval_fn, val_set, max_samples)
            pipeline = optimizer.pipeline
        except Exception as e:
            print("Warning: ", e)
            traceback.print_exc()
            try:
                print("Optimized code: ", optimizer.get_pipeline_code())
            except:
                pass   
        if steps == 6:
            break

test_acc = eval_dataset(test_set, eval_fn, pipeline, max_samples)
results["test_acc"].append(test_acc)
pipeline.save(f"./models/{args.task}_{args.evaluation_engine}_{args.test_engine}_{time_stamp}/model_final.tg")  
pipeline_code = optimizer.get_best_code()
with open(f"./models/{args.task}_{args.evaluation_engine}_{args.test_engine}_{time_stamp}/pipeline_code_final.py", "w") as f:
    f.write(pipeline_code)      

# Also dump the final results
import json
with open(f"./models/{args.task}_{args.evaluation_engine}_{args.test_engine}_{time_stamp}/results.json", "w") as f:
    json.dump(results, f)