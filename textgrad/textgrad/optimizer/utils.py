import re
import json
import concurrent.futures
from tqdm import tqdm
import numpy as np
from dotenv import load_dotenv
from statistics import multimode

import textgrad as tg
from textgrad.tasks import load_instance_task
from .optimizer import TextualGradientDescent

# Load environment variables
load_dotenv(override=True)

class MajorityVoting:
    """Ensemble method using majority voting for predictions."""

    def __init__(self):
        pass

    def __call__(self, predictions):
        ANSWER_PATTERN_MULTICHOICE = r"(?i)Answer\s*:\s*([A-D])"
        pred_labels = []
        for pred in predictions:
            match = re.search(ANSWER_PATTERN_MULTICHOICE, pred.value)
            extracted_answer = match.group(1) if match else None
            pred_labels.append(extracted_answer)
        
        modes = multimode(pred_labels)
        return tg.Variable(f"Answer: {modes[0]}", role_description="Majority ensemble")

def get_zeroshot_answer(question, llm_engine):
    """
    Get the zero-shot answer from an LLM without optimizing the response at test time.
    
    Args:
        question (str): The question to be answered.
        llm_engine: The language model engine to use.
    
    Returns:
        tg.Variable: The LLM's response wrapped in a textgrad Variable.
    """
    STARTING_SYSTEM_PROMPT = (
        "You are ChatGPT, a large language model trained by OpenAI, based on the GPT-4 architecture."
        + "\nKnowledge cutoff: 2023-12\nCurrent date: 2024-04-01"
    )
    system_prompt = tg.Variable(
        STARTING_SYSTEM_PROMPT, 
        requires_grad=False, 
        role_description="system prompt to the language model"
    )
    model = tg.BlackboxLLM(llm_engine, system_prompt)
    response = model(tg.Variable(question, requires_grad=False, role_description="question to the language model"))
    return response

def run_test_time_training(sample, args, llm_engine):
    """
    Perform test-time training on a single sample.
    
    Args:
        sample: A tuple containing (question, answer, test_time_objective, instance_eval_fn).
        args: Configuration arguments.
        llm_engine: The language model engine to use.
    
    Returns:
        tuple: (performance_history, predictions, question, answer)
    """
    performance_history = []
    question, answer, test_time_objective, instance_eval_fn = sample
    zero_shot_response = get_zeroshot_answer(question, llm_engine)
    
    instance_var = tg.Variable(
        zero_shot_response.value,
        requires_grad=True,
        role_description="creative and precise solution and the prediction for the multiple choice question"
    )
    
    # Evaluate the zero-shot response
    performance_history.append(int(instance_eval_fn(instance_var)))
    
    optimizer = args.optimizer(
        engine=llm_engine, 
        parameters=[instance_var], 
        constraints=["The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD."]
    )

    predictions = [tg.Variable(instance_var.value, role_description=instance_var.role_description)]
    
    # Start test-time training
    for _ in range(args.max_iterations):
        optimizer.zero_grad()
        # Compute the test-time loss
        test_time_loss = test_time_objective(instance_var)
        test_time_loss.backward()
        optimizer.step()
        performance_history.append(int(instance_eval_fn(instance_var)))
        predictions.append(tg.Variable(instance_var.value, role_description=instance_var.role_description))
    
    ensembler = MajorityVoting()
    ensembled_prediction = ensembler(predictions)
    performance_history.append(instance_eval_fn(ensembled_prediction))
    predictions.append(ensembled_prediction)
    return performance_history, predictions, question, answer

def optimize_solution(
    task="MMLU_machine_learning",
    engine="gpt-4o-mini",
    max_iterations=3,
    optimizer_class=TextualGradientDescent,
    num_threads=64
):
    """
    Optimize prompts for a given task using test-time training.
    
    Args:
        task (str): The task to evaluate the model on.
        engine (str): The API to use for evaluation.
        max_iterations (int): The maximum number of test-time update iterations.
        optimizer_class: The optimizer class to use.
        num_threads (int): The number of threads for concurrent evaluation.
    
    Returns:
        float: The average final performance score.
        dict: All solutions with predictions and answers.
    """
    class Args:
        """Simple class to hold configuration parameters."""
        def __init__(self, task, engine, max_iterations, optimizer, num_threads):
            self.task = task
            self.engine = engine
            self.max_iterations = max_iterations
            self.optimizer = optimizer
            self.num_threads = num_threads

    args = Args(task, engine, max_iterations, optimizer_class, num_threads)
    llm_engine = tg.get_engine(engine_name=args.engine)
    tg.set_backward_engine(llm_engine, override=True)
    test_set = load_instance_task(args.task, evaluation_api=llm_engine)
    
    all_solutions = {}
    all_history = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_threads) as executor:
        futures = [
            executor.submit(run_test_time_training, sample, args, llm_engine)
            for sample in test_set
        ]
        
        for future in concurrent.futures.as_completed(futures):
            performance_history, predictions, question, answer = future.result()
            all_solutions[question] = {
                "predictions": [p.value for p in predictions],
                "answer": answer
            }
            all_history.append(performance_history)
    
    average_final_score = np.array(all_history).mean(axis=0)[-1]
    return average_final_score, all_solutions

if __name__ == "__main__":
    import argparse

    def main():
        parser = argparse.ArgumentParser(description="Optimize a prompt for a task.")
        parser.add_argument("--task", type=str, default="MMLU_machine_learning", help="The task to evaluate the model on.")
        parser.add_argument("--engine", type=str, default="gpt-4o-mini", help="The API to use for evaluation.")
        parser.add_argument("--max_iterations", type=int, default=2, help="The maximum number of iterations of test-time updates.")
        parser.add_argument("--optimizer", type=str, default="TextualGradientDescent", help="Optimizer to use.")
        parser.add_argument("--num_threads", type=int, default=64, help="The number of threads to use for evaluation.")
        args = parser.parse_args()
        
        # Map optimizer string to actual class
        optimizer_map = {
            "TextualGradientDescent": TextualGradientDescent,
            # Add other optimizers here if needed
        }
        optimizer_class = optimizer_map.get(args.optimizer, TextualGradientDescent)
        
        average_score, solutions = optimize_solution(
            task=args.task,
            engine=args.engine,
            max_iterations=args.max_iterations,
            optimizer_class=optimizer_class,
            num_threads=args.num_threads
        )
        print(average_score)

    main()
