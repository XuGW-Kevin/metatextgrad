import concurrent
import datetime
import os
from textgrad.model import Pipeline
from textgrad.tasks.dspy import DSPyDataset
from dotenv import load_dotenv
import traceback

load_dotenv(override=True)

from typing import Union
from textgrad.engine import EngineLM
from tqdm import tqdm
from textgrad.tasks import load_task
import textgrad
from textgrad import Variable
import numpy as np
import random
from textgrad.autograd.algebra import Aggregate, Extend, Split, Extract
import re 
import json
import dspy

def set_seed(seed):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)

def run_prompt_optimization(
    optimizer_cls: type,
    task: str = "BBH_word_sorting",
    evaluation_engine: str = "gpt-4o",
    optimizer_engine: str = "gpt-4o",
    test_engine: str = "gpt-4o-mini",
    batch_size: int = 3,
    max_epochs: int = 3,
    seed: int = 42,
    run_validation: bool = True,
    do_not_run_larger_model: bool = True,
    num_threads: int = 128,
):
    """
    Wraps the core logic of the original script into a single function that can be called directly.
    You can customize the parameters or use defaults.
    """
    print("-" * 80)
    print("Running meta optimization inner loop")
    print("-" * 80)
    
    # Set random seeds for reproducibility
    set_seed(seed)
    
    # Create a time stamp for saving models and logs
    time_stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    model_save_dir = f"./meta_learned_models/{task}_{evaluation_engine}_{test_engine}_{time_stamp}"
    os.makedirs(model_save_dir, exist_ok=True)

    # Initialize engines
    llm_api_eval = textgrad.get_engine(engine_name=evaluation_engine)
    llm_api_optimizer = textgrad.get_engine(engine_name=optimizer_engine)
    llm_api_test = textgrad.get_engine(engine_name=test_engine)
    textgrad.set_backward_engine(llm_api_eval, override=True)

    # Load data and associated evaluation function
    train_set, val_set, test_set, eval_fn = load_task(task, evaluation_api=llm_api_eval)

    STARTING_SYSTEM_PROMPT = train_set.get_task_description()
    train_loader = textgrad.tasks.DataLoader(train_set, batch_size=batch_size, shuffle=True)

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
        """
        Evaluate a single sample against the provided evaluation function.
        """
        x, y = item
        x = textgrad.Variable(x, requires_grad=False, role_description="query to the language model")
        y = textgrad.Variable(y, requires_grad=False, role_description="correct answer for the query")
        response = model(x)
        try:
            # If the evaluation function accepts keyword arguments
            eval_output_variable = eval_fn(inputs=dict(prediction=response, ground_truth_answer=y))
            return int(eval_output_variable.value)
        except:
            # If the evaluation function expects a list
            eval_output_variable = eval_fn([x, y, response])
            eval_output_parsed = eval_fn.parse_output(eval_output_variable)
            return int(eval_output_parsed)
    
    def eval_sample_multiple_times(sample, eval_fn, model, num_evals=5):
        results = [eval_sample(sample, eval_fn, model) for _ in range(num_evals)]
        return np.mean(results)

    def eval_dataset(dataset, eval_fn, model, max_samples: int = None, num_evals=5):
        """
        Evaluate the entire dataset in parallel using multiple threads. 
        Returns a list of accuracy values (usually 1 or 0 for each sample).
        """
        if max_samples is None:
            max_samples = len(dataset)
        accuracy_list = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = []
            for i, sample in enumerate(dataset):
                if i >= max_samples:
                    break
                future = executor.submit(eval_sample_multiple_times, sample, eval_fn, model, num_evals)
                futures.append(future)

            tqdm_loader = tqdm(concurrent.futures.as_completed(futures), total=len(futures), position=0)
            for future in tqdm_loader:
                acc_item = future.result()
                accuracy_list.append(acc_item)
                tqdm_loader.set_description(f"Accuracy: {np.mean(accuracy_list):.3f}")
        return np.mean(accuracy_list)

    def run_validation_revert(results, pipeline, optimizer, val_fn, val_set, max_samples):
        """
        Runs validation and reverts the pipeline if the performance is worse than the previous checkpoint.
        """
        val_performance = eval_dataset(val_set, val_fn, pipeline, max_samples, num_evals=1)
        previous_performance = results["validation_acc"][-1]
        print("Current validation performance:", val_performance)
        print("Previous validation performance:", previous_performance)
        
        # Revert if performance is worse; otherwise keep new changes
        if val_performance < previous_performance:
            optimizer.revert(revert=True)
            val_performance = previous_performance
        else:
            optimizer.revert(revert=False)

        results["validation_acc"].append(val_performance)

    # Test zero-shot performance on the evaluation_engine if required
    system_prompt = Variable(
        STARTING_SYSTEM_PROMPT, 
        requires_grad=True, 
        role_description="system prompt to the language model"
    )
    model_evaluation = textgrad.BlackboxLLM(llm_api_eval, system_prompt)

    if not do_not_run_larger_model:
        reference_accuracy = np.mean(eval_dataset(test_set, eval_fn, model_evaluation))
        print(f"Reference (zero-shot) accuracy with {evaluation_engine}: {reference_accuracy:.3f}")

    # Initialize the pipeline using test_engine
    pipeline = SimplePipeline(llm_api_test)

    # Select the optimizer
    optimizer = optimizer_cls(engine=llm_api_optimizer, pipeline=pipeline)

    max_samples = None

    results = {"validation_acc": []}
    init_val_acc = eval_dataset(val_set, eval_fn, pipeline, max_samples)
    results["validation_acc"].append(init_val_acc)

    print(f"Initial val accuracy: {init_val_acc:.3f}")

    # Training loop
    for epoch in range(max_epochs):
        for steps, (batch_x, batch_y) in enumerate((pbar := tqdm(train_loader, position=0))):
            pbar.set_description(f"Training step {steps}. Epoch {epoch}")
            try:
                optimizer.zero_grad()
                losses = []
                for (x, y) in zip(batch_x, batch_y):
                    x_var = Variable(x, requires_grad=False, role_description="query to the language model")
                    y_var = Variable(y, requires_grad=False, role_description="correct answer for the query")
                    response = pipeline(x_var)
                    
                    # Attempt to use keyword arguments. If that fails, fallback to positional
                    try:
                        eval_output_variable = eval_fn(inputs=dict(prediction=response, ground_truth_answer=y_var))
                    except:
                        eval_output_variable = eval_fn([x_var, y_var, response])
                    
                    losses.append(eval_output_variable)
                
                total_loss = textgrad.sum(losses)
                total_loss.backward()
                try:
                    optimizer.step()
                except Exception as e:
                    print("Warning:", e)
                    traceback.print_exc()
                    return 0
                
                pipeline = optimizer.pipeline
                pipeline_code = optimizer.get_pipeline_code()
                
                # Save pipeline code at each training step
                with open(os.path.join(model_save_dir, f"pipeline_code_{epoch}_{steps}.py"), "w") as f:
                    f.write(pipeline_code)
                
                # Save the pipeline
                pipeline.save(os.path.join(model_save_dir, f"model_{epoch}_{steps}.tg"))

                # If validation is enabled, run validation and revert if needed
                if run_validation:
                    run_validation_revert(results, pipeline, optimizer, eval_fn, val_set, max_samples)
                pipeline = optimizer.pipeline

            except Exception as e:
                print("Warning:", e)
                traceback.print_exc()

            # Limit the number of steps if desired (original script broke after 3 steps per epoch)
            if steps == 2:
                break

    pipeline.save(os.path.join(model_save_dir, "model_final.tg"))

    # Retrieve the best pipeline code and save it
    pipeline_code = optimizer.get_best_code()
    with open(os.path.join(model_save_dir, "pipeline_code_final.py"), "w") as f:
        f.write(pipeline_code)

    # Save final results
    with open(os.path.join(model_save_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print(f"All artifacts are saved in: {model_save_dir}")

    return results["validation_acc"][-1]

def run_prompt_optimization_dspy(
    optimizer_cls: type,
    task: str = "BBH_word_sorting",
    evaluation_engine: str = "gpt-4o",
    optimizer_engine: str = "gpt-4o",
    test_engine: str = "gpt-4o-mini",
    max_epochs: int = 3,
    num_threads: int = 128,
):  
    class DSPyPipeline(dspy.Module):
        def __init__(self):
            super().__init__()
            self.cot = dspy.ChainOfThought("question -> answer")

        def forward(self, question):
            answer = self.cot(question=question).answer
            return dspy.Prediction(answer=answer)
        
        
    def dspy_improve(dataset_name: str, pipeline: DSPyPipeline, iter: int, save_path: str, evaluation_engine: str, test_engine: str, optimizer_engine: str):
        optimizer_lm = dspy.LM('openai/'+optimizer_engine, max_tokens=2000, cache=False)
        test_lm = dspy.LM('openai/'+test_engine, max_tokens=2000, cache=False)
        dspy.configure(lm=test_lm)

        dataset = DSPyDataset(dataset_name=dataset_name, evaluation_api=evaluation_engine)
        module = pipeline

        kwargs = dict(num_threads=num_threads, display_progress=True, display_table=5)
        test_evaluate = dspy.Evaluate(devset=dataset.test, metric=dataset.metric, **kwargs)
        test_evaluate(module)

        kwargs = dict(num_threads=num_threads, teacher_settings=dict(lm=optimizer_lm), prompt_model=test_lm, auto="medium")
        optimizer = dspy.MIPROv2(metric=dataset.metric, **kwargs)

        kwargs = dict(requires_permission_to_run=False, max_bootstrapped_demos=8, max_labeled_demos=8)
        optimized_module = optimizer.compile(module, trainset=dataset.train, valset=dataset.dev,**kwargs)

        kwargs = dict(num_threads=num_threads, display_progress=True, display_table=5)
        test_evaluate = dspy.Evaluate(devset=dataset.test, metric=dataset.metric, **kwargs)
        performance = test_evaluate(optimized_module) / 100

        os.makedirs(save_path + f"/{dataset_name}_MIPROv2_{8}_demos_{iter}", exist_ok=True)
        optimized_module.save(save_path + f"/{dataset_name}_MIPROv2_{8}_demos_{iter}/program.json", save_program=False)
        with open(save_path + f"/{dataset_name}_MIPROv2_{8}_demos_{iter}/code.py", "w") as f:
            f.write("import dspy\n\n")
            f.write(optimized_module.__source__)
        return performance

    pipeline = DSPyPipeline()
    pipeline.task_description = "The task is BBH Dyck Languages. The model should complete the rest of the sequence, making sure that the parentheses are closed properly."
    optimizer = optimizer_cls(pipeline)
    time_stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    model_save_dir = f"./meta_learned_models/{task}_{evaluation_engine}_{test_engine}_{time_stamp}_dspy"
    best_score = 0  
    for i in range(max_epochs):
        score = dspy_improve(task, optimizer.pipeline, i, model_save_dir, evaluation_engine, test_engine, optimizer_engine)
        optimizer.step()
        print(f"Performance of the {i}-th optimization: {score}\n")
        if score > best_score:
            best_score = score
            optimizer.revert(revert=False)
        else:
            optimizer.revert(revert=True)
    return best_score