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

def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)

def config():
    parser = argparse.ArgumentParser(description="Best of N.")
    parser.add_argument("--task", type=str, default="MMLUs", help="The task to evaluate the model on.")
    parser.add_argument("--evaluation_engine", type=str, default="gpt-4o", help="The API to use for evaluation.")
    parser.add_argument("--test_engine", type=str, default="gpt-4o-mini", help="The API to use for evaluation.")
    parser.add_argument("--batch_size", type=int, default=3, help="The batch size to use for training.")
    parser.add_argument("--max_epochs", type=int, default=1, help="The maximum number of epochs to train for.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_threads", type=int, default=128, help="The number of threads to use for evaluation.")
    return parser.parse_args()

args = config()

time_stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
os.makedirs(f"./models/{args.task}_{args.evaluation_engine}_{args.test_engine}_{time_stamp}", exist_ok=True)

set_seed(args.seed)
llm_api_eval = tg.get_engine(engine_name=args.evaluation_engine)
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
    responses = []
    x = tg.Variable(x, requires_grad=False, role_description="query to the language model")
    y = tg.Variable(y, requires_grad=False, role_description="correct answer for the query")
    for _ in range(8):
        responses.append(model(x))
    responses_text = "\n".join(
        [f"Answer {i+1}: {r.value}" for i, r in enumerate(responses)]
    )
    aggregation_prompt = (
        f"Task Description: {STARTING_SYSTEM_PROMPT}\n\n"
        f"Question: {x.value}\n\n"
        "The model generated the following answers:\n"
        f"{responses_text}\n\n"
        "Please analyze the above answers and select the most accurate answer as the final response. "
        "Return only the final answer."
    )
    aggregation_variable = tg.Variable(
        aggregation_prompt, 
        requires_grad=False, 
        role_description="prompt for self consistency aggregation"
    )
    response = model(aggregation_variable)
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

# Testing the 0-shot performance of the evaluation engine
system_prompt = tg.Variable(STARTING_SYSTEM_PROMPT, 
                            requires_grad=True, 
                            role_description="system prompt to the language model")
model_evaluation = tg.BlackboxLLM(llm_api_eval, system_prompt)
pipeline =  SimplePipeline(llm_api_test)

eval_acc = eval_dataset(val_set, eval_fn, pipeline)
print("Validation Accuracy: ", np.mean(eval_acc))

test_acc = eval_dataset(test_set, eval_fn, pipeline)
print("Test Accuracy: ", np.mean(test_acc))
