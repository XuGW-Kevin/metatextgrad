from abc import ABC, abstractmethod
import inspect
import copy
from typing import Type, List, Union
from collections import defaultdict
from textgrad.variable import Variable
from textgrad import logger
from textgrad.engine import EngineLM
from textgrad.model import Pipeline
from textgrad.autograd import FormattedLLMCall
from textgrad.config import validate_engine_or_get_default
from concurrent.futures import ThreadPoolExecutor, as_completed
from textgrad.tasks import load_task
from .optimizer_prompts import construct_tgd_prompt, OPTIMIZER_SYSTEM_PROMPT, GRADIENT_TEMPLATE, GRADIENT_MULTIPART_TEMPLATE, PIPELINE_SYSTEM_PREFIX_TEXTGRAD, PIPELINE_SYSTEM_MID_TEXTGRAD, PIPELINE_SYSTEM_SUFFIX_TEXTGRAD, PIPELINE_SYSTEM_PREFIX_DSPY, PIPELINE_SYSTEM_MID_DSPY, PIPELINE_SYSTEM_SUFFIX_DSPY, PIPELINE_SYSTEM_PREFIX, PIPELINE_SYSTEM_MID, PIPELINE_SYSTEM_SUFFIX
import os
import json
import datetime
from .meta_utils import run_prompt_optimization, run_prompt_optimization_dspy
import traceback
import re
import random
import dspy
import linecache
import types
import sys
from contextlib import contextmanager

class FileLoggerWriter:
    def __init__(self, file_path):
        self.file_path = file_path
        os.makedirs(os.path.dirname(file_path), exist_ok=True) 
        self.file = open(file_path, "a", encoding="utf-8")
    
    def write(self, message):
        message = message.strip()
        if message:
            self.file.write(message + "\n")
    
    def flush(self):
        self.file.flush()

    def close(self):
        self.file.close()

class TeeWriter:
    def __init__(self, *writers):
        self.writers = writers

    def write(self, s):
        for writer in self.writers:
            writer.write(s)

    def flush(self):
        for writer in self.writers:
            writer.flush()
                
@contextmanager
def redirect_stdout_to_file_and_stdout(file_path):
    original_stdout = sys.stdout
    file_logger = FileLoggerWriter(file_path)
    sys.stdout = TeeWriter(original_stdout, file_logger)
    try:
        yield
    finally:
        sys.stdout = original_stdout
        file_logger.close()
        
def patch_class_source(cls):
    # Check if the class has a __source__ attribute with the desired source code.
    if hasattr(cls, '__source__'):
        source_code = cls.__source__
        # Create a fake filename for the patched source.
        fake_filename = f"<patched_{cls.__name__}>.py"
        
        # Create a fake module and assign it a __file__ attribute.
        fake_module_name = f"patched_{cls.__name__}_module"
        fake_module = types.ModuleType(fake_module_name)
        fake_module.__file__ = fake_filename
        # Insert the fake module into sys.modules.
        sys.modules[fake_module_name] = fake_module
        
        # Set the class's __module__ attribute to point to the fake module.
        cls.__module__ = fake_module_name
        
        # Register the fake file in linecache with the source code.
        source_lines = [line + "\n" for line in source_code.splitlines()]
        linecache.cache[fake_filename] = (len(source_code), None, source_lines, fake_filename)

def get_gradient_and_context_text(variable) -> Union[str, List[Union[str, bytes]]]:
    """For the variable, aggregates and returns 
    i. the gradients 
    ii. the context for which the gradients are computed.

    This is used by the optimizer.  
    :return: A string containing the aggregated gradients and their corresponding context.
    :rtype: str
    """

    gradient_content = []
    for g in variable.gradients:
        if variable.gradients_context[g] is None:
            gradient_content.append(g.value)
        else:
            # If context is a list, we handle it differently.
            context = variable.gradients_context[g]
            if isinstance(context["context"], str):
                # The context could be all string.
                criticism_and_context = GRADIENT_TEMPLATE.format(
                    feedback=g.value, **context)
                gradient_content.append(criticism_and_context)
            elif isinstance(context["context"], list):
                # The context may have a list of images / strings. In this case, we need to handle it differently.
                context_prompt = GRADIENT_MULTIPART_TEMPLATE.format(**context, feedback=g.value)
                criticism_and_context = context["context"] + [context_prompt]
                gradient_content.extend(criticism_and_context)
            else:
                raise ValueError("Context must be either a string or a list.")
    
    # Check if all instances are string
    if all(isinstance(i, str) for i in gradient_content):
        return "\n".join(gradient_content)
    else:
        return gradient_content


class Optimizer(ABC):
    """
    Base class for all optimizers.

    :param parameters: The list of parameters to optimize.
    :type parameters: List[Variable]

    :Methods:
        - zero_grad(): Clears the gradients of all parameters.
        - step(): Performs a single optimization step.
    """

    def __init__(self, parameters: List[Variable]=None, pipeline: Union[Pipeline,dspy.Module]=None):
        assert (pipeline is not None) or (parameters is not None and (len(parameters) > 0)), "Either provide a pipeline or a list of parameters to optimize."
        if (pipeline is not None) and (parameters is not None and (len(parameters) > 0)):
            assert parameters == pipeline.parameters(), "You cannot provide both a pipeline and a list of parameters to optimize. Please provide exactly one of them."
        if pipeline is not None:
            parameters = pipeline.parameters()
            self.pipeline = pipeline
            self.best_pipeline = copy.deepcopy(pipeline)
        # for parameter in parameters:
        #     if type(parameter.value) !=  str:
        #         raise NotImplementedError(f"We cannot yet update multimodal content and this data type: {type(parameter.value)}. We can only evaluate gradients using multimodal models. This may change soon (looking at you, GPT-5).")
        self.parameters = parameters
        if pipeline is not None:
            if hasattr(self.best_pipeline, "parameters"):
                self.best_parameters = self.best_pipeline.parameters()
            else:
                self.best_parameters = copy.deepcopy(parameters)
        else:
            self.best_parameters = copy.deepcopy(parameters)
        
    def zero_grad(self):
        """
        Clears the gradients of all parameters.
        """
        for p in self.parameters:
            p.gradients = set()

    @abstractmethod
    def step(self):
        """
        Performs a single optimization step.
        """
        pass

    def get_pipeline_code(self):
        assert hasattr(self, "pipeline"), "This optimizer does not have a pipeline."
        if hasattr(self.pipeline, "__source__"):
            return self.pipeline.__source__
        return inspect.getsource(type(self.pipeline))

    def get_best_code(self):
        assert hasattr(self, "best_pipeline"), "This optimizer does not have a pipeline."
        if hasattr(self.best_pipeline, "__source__"):
            return self.best_pipeline.__source__
        return inspect.getsource(type(self.best_pipeline))
    
    def revert(self, revert=False):
        if revert:
            if not hasattr(self, "pipeline"):
                self.parameters = copy.deepcopy(self.best_parameters)
            if hasattr(self, "pipeline"):
                self.pipeline = copy.deepcopy(self.best_pipeline)
                self.parameters = self.pipeline.parameters()
        else:
            if not hasattr(self, "pipeline"):
                self.best_parameters = copy.deepcopy(self.parameters)
            if hasattr(self, "pipeline"):
                self.best_pipeline = copy.deepcopy(self.pipeline)
                self.best_parameters = self.best_pipeline.parameters()
                
    def get_pipeline(self):
        if hasattr(self, "pipeline"):
            return self.pipeline
        return None

class TextualGradientDescent(Optimizer):
    """
    Optimize a TextGrad pipeline by producing better prompts for the components of the pipeline.
    """
    task_description = "You are part of an optimization system that improves text (i.e., variable). You will be asked to creatively and critically improve prompts, solutions to problems, code, or any other text-based variable. "
    optimizer_type = "prompt"
    
    def __init__(self, 
                 parameters: List[Variable]=None, 
                 pipeline: Pipeline=None,
                 verbose: int=0, 
                 engine: Union[EngineLM, str]=None, 
                 constraints: List[str]=None,
                 new_variable_tags: List[str]=None,
                 optimizer_system_prompt: str=OPTIMIZER_SYSTEM_PROMPT,
                 in_context_examples: List[str]=None,
                 gradient_memory: int=0):
        """TextualGradientDescent optimizer

        :param engine: the engine to use for updating variables
        :type engine: EngineLM
        :param parameters: the parameters to optimize
        :type parameters: List[Variable]
        :param verbose: whether to print iterations, defaults to 0
        :type verbose: int, optional
        :param constraints: a list of natural language constraints, defaults to []
        :type constraints: List[str], optional
        :param optimizer_system_prompt: system prompt to the optimizer, defaults to textgrad.prompts.OPTIMIZER_SYSTEM_PROMPT. Needs to accept new_variable_start_tag and new_variable_end_tag
        :type optimizer_system_prompt: str, optional
        :param in_context_examples: a list of in-context examples, defaults to []
        :type in_context_examples: List[str], optional
        :param gradient_memory: the number of past gradients to store, defaults to 0
        :type gradient_memory: int, optional
        """
        super().__init__(parameters=parameters, pipeline=pipeline)

        if new_variable_tags is None:
            new_variable_tags = ["<IMPROVED_VARIABLE>", "</IMPROVED_VARIABLE>"]

        self.engine = validate_engine_or_get_default(engine)
        self.verbose = verbose
        self.constraints = constraints if constraints is not None else []
        self.optimizer_system_prompt = self.task_description + optimizer_system_prompt.format(new_variable_start_tag=new_variable_tags[0], new_variable_end_tag=new_variable_tags[1])
        self.do_constrained = (len(self.constraints) > 0)
        self.new_variable_tags = new_variable_tags
        self.in_context_examples = in_context_examples if in_context_examples is not None else []
        self.do_in_context_examples = (len(self.in_context_examples) > 0)
        self.gradient_memory = gradient_memory
        self.gradient_memory_dict = defaultdict(list)
        self.do_gradient_memory = (gradient_memory > 0)

    @property
    def constraint_text(self):
        """
        Returns a formatted string representation of the constraints.

        :return: A string containing the constraints in the format "Constraint {index}: {constraint}".
        :rtype: str
        """
        constraints_ordered = [f"Constraint {i+1}: {constraint}" for i, constraint in enumerate(self.constraints)]
        return "\n".join(constraints_ordered)
    
    def get_gradient_memory_text(self, variable: Variable):
        grad_memory = ""
        variable_grad_memory = self.gradient_memory_dict[variable][-self.gradient_memory:]
        for i, grad_info in enumerate(variable_grad_memory):
            grad_memory += f"\n<FEEDBACK-{i+1}> {grad_info['value']}</FEEDBACK-{i+1}>\n"
        return grad_memory
    
    def update_gradient_memory(self, variable: Variable):
        self.gradient_memory_dict[variable].append({"value": variable.get_gradient_text()})
    
    def _update_prompt(self, variable: Variable) -> Union[str, List[Union[str, bytes]]]:
        grad_memory = self.get_gradient_memory_text(variable)
        optimizer_information = {
            "variable_desc": variable.get_role_description(),
            "variable_value": variable.value,
            "variable_grad": get_gradient_and_context_text(variable),
            "variable_short": variable.get_short_value(),
            "constraint_text": self.constraint_text,
            "new_variable_start_tag": self.new_variable_tags[0],
            "new_variable_end_tag": self.new_variable_tags[1],
            "in_context_examples": "\n".join(self.in_context_examples),
            "gradient_memory": grad_memory
        }
        
        prompt = construct_tgd_prompt(do_constrained=self.do_constrained, 
                                      do_in_context_examples=(self.do_in_context_examples and (len(self.in_context_examples) > 0)),
                                      do_gradient_memory=(self.do_gradient_memory and (grad_memory != "")),
                                      **optimizer_information)
        
        logger.info(f"TextualGradientDescent prompt for update", extra={"prompt": prompt})
        return prompt

    def step(self):
        """
        Perform a single optimization step.
        This method updates the parameters of the optimizer by generating new text using the engine and updating the parameter values accordingly.
        It also logs the optimizer response and the updated text.
        Returns:
            None
        """
        for parameter in self.parameters:
            prompt_update_parameter = self._update_prompt(parameter)
            new_text = self.engine(prompt_update_parameter, system_prompt=self.optimizer_system_prompt)
            logger.info(f"TextualGradientDescent optimizer response", extra={"optimizer.response": new_text})
            try:
                new_value = new_text.split(self.new_variable_tags[0])[1].split(self.new_variable_tags[1])[0].strip()
            # Check if we got a cannot be indexed error
            except IndexError:
                logger.error(f"TextualGradientDescent optimizer response could not be indexed", extra={"optimizer.response": new_text})
                raise IndexError(f"TextualGradientDescent optimizer response could not be indexed. This can happen if the optimizer model cannot follow the instructions. You can try using a stronger model, or somehow reducing the context of the optimization. Response: {new_text}")
            parameter.set_value(new_value)
            logger.info(f"TextualGradientDescent updated text", extra={"parameter.value": parameter.value})
            if self.verbose:
                print("-----------------------TextualGradientDescent------------------------")
                print(parameter.value)
            
            if self.do_gradient_memory:
                self.update_gradient_memory(parameter)


class TextualGradientDescentwithMomentum(Optimizer):
    """
    Optimize a TextGrad pipeline by producing better prompts for the components of the pipeline.
    """
    task_description = "You are part of an optimization system that improves text (i.e., variable). You will be asked to creatively and critically improve prompts, solutions to problems, code, or any other text-based variable. "
    optimizer_type = "prompt"
    
    def __init__(self, 
                 engine: Union[str, EngineLM], 
                 parameters: List[Variable]=None, 
                 pipeline: Pipeline=None,
                 momentum_window: int = 0, 
                 constraints: List[str]=None,
                 new_variable_tags: List[str]=None,
                 in_context_examples: List[str]=None,
                 optimizer_system_prompt: str=OPTIMIZER_SYSTEM_PROMPT):
        super().__init__(parameters=parameters, pipeline=pipeline)
        
        if new_variable_tags is None:
            new_variable_tags = ["<IMPROVED_VARIABLE>", "</IMPROVED_VARIABLE>"]

        self.engine = validate_engine_or_get_default(engine)
        
        if momentum_window == 0:
            return TextualGradientDescent(engine=engine, parameters=parameters, constraints=constraints)

        # Each item in the momentum storage will include past value and the criticism
        self.momentum_storage = [[] for _ in range(len(parameters))]
        self.momentum_window = momentum_window
        self.do_momentum = True
        self.constraints = constraints if constraints is not None else []
        self.do_constrained = (len(self.constraints) > 0)
        self.optimizer_system_prompt = self.task_description + optimizer_system_prompt.format(new_variable_start_tag=new_variable_tags[0], new_variable_end_tag=new_variable_tags[1])
        self.new_variable_tags = new_variable_tags
        self.in_context_examples = in_context_examples if in_context_examples is not None else []
        self.do_in_context_examples = (len(self.in_context_examples) > 0)

        logger.info(f"TextualGradientDescent initialized with momentum window: {momentum_window}")

    @property
    def constraint_text(self):
        constraints_ordered = [f"Constraint {i+1}: {constraint}" for i, constraint in enumerate(self.constraints)]
        return "\n".join(constraints_ordered)
    
    def _update_prompt(self, variable: Variable, momentum_storage_idx: int):
        past_values = ""
        
        past_n_steps = self.momentum_storage[momentum_storage_idx]
        for i, step_info in enumerate(past_n_steps):
            past_values += f"\n{variable.get_role_description()} at Step {i + 1}: {step_info['value']}.\n"

        optimizer_information = {
            "variable_desc": variable.get_role_description(),
            "variable_value": variable.value,
            "variable_grad": variable.get_gradient_text(),
            "variable_short": variable.get_short_value(),
            "constraint_text": self.constraint_text,
            "past_values": past_values,
            "new_variable_start_tag": self.new_variable_tags[0],
            "new_variable_end_tag": self.new_variable_tags[1],
            "in_context_examples": "\n".join(self.in_context_examples)
        }
        
        prompt = construct_tgd_prompt(do_momentum=(self.do_momentum and (past_values != "")), 
                                      do_constrained=self.do_constrained, 
                                      do_in_context_examples=(self.do_in_context_examples and (len(self.in_context_examples) > 0)),
                                      **optimizer_information)
        
        logger.info(f"TextualGradientwithMomentum prompt for update", extra={"prompt": prompt})


    def _update_momentum_storage(self, variable: Variable, momentum_storage_idx: int):
        if len(self.momentum_storage[momentum_storage_idx]) >= self.momentum_window:
            self.momentum_storage[momentum_storage_idx].pop(0)
        
        self.momentum_storage[momentum_storage_idx].append({"value": variable.value, "gradients": get_gradient_and_context_text(variable)})
        
    def step(self):
        for idx, parameter in enumerate(self.parameters):
            self._update_momentum_storage(parameter, momentum_storage_idx=idx)
            prompt_update_parameter = self._update_prompt(parameter, momentum_storage_idx=idx)
            new_text = self.engine(prompt_update_parameter, system_prompt=self.optimizer_system_prompt)
            logger.info(f"TextualGradientDescentwithMomentum optimizer response", extra={"optimizer.response": new_text})
            try:
                new_value = new_text.split(self.new_variable_tags[0])[1].split(self.new_variable_tags[1])[0].strip()
            # Check if we got a cannot be indexed error
            except IndexError:
                logger.error(f"TextualGradientDescent optimizer response could not be indexed", extra={"optimizer.response": new_text})
                raise IndexError(f"TextualGradientDescent optimizer response could not be indexed. This can happen if the optimizer model cannot follow the instructions. You can try using a stronger model, or somehow reducing the context of the optimization. Response: {new_text}")
            parameter.set_value(new_value)
            logger.info(f"TextualGradientDescentwithMomentum updated text", extra={"parameter.value": parameter.value})


class PipelineOptimizer(Optimizer):
    """
    Optimize a TextGrad pipeline by producing a more systematic/hierarchical pipeline structure.
    """
    prompt_prefix_textgrad = PIPELINE_SYSTEM_PREFIX_TEXTGRAD
    prompt_mid_textgrad = PIPELINE_SYSTEM_MID_TEXTGRAD
    prompt_suffix_textgrad = PIPELINE_SYSTEM_SUFFIX_TEXTGRAD
    prompt_prefix_dspy = PIPELINE_SYSTEM_PREFIX_DSPY
    prompt_mid_dspy = PIPELINE_SYSTEM_MID_DSPY
    prompt_suffix_dspy = PIPELINE_SYSTEM_SUFFIX_DSPY
    task_description = "Please produce only the code for the pipeline, with a more systematic or hierarchical structure if possible."
    optimizer_type = "structure"
    
    def __init__(self, pipeline : Union[Pipeline,dspy.Module], engine : Union[EngineLM, str]=None):
        super().__init__(pipeline=pipeline)
        self.engine = validate_engine_or_get_default("claude-3-5-sonnet-20241022") # we must use claude-3-5-sonnet-20241022 for pipeline optimization since it is difficult, so we ignore the engine parameter
        self.pipeline_engine = self.pipeline.engine if hasattr(self.pipeline, "engine") else None
        self.pipeline.__source__ = inspect.getsource(type(self.pipeline))
        if "STARTING_SYSTEM_PROMPT" in self.pipeline.__source__:
            self.pipeline.__source__ = self.pipeline.__source__.replace("STARTING_SYSTEM_PROMPT", '"'+pipeline.task_description+'"')
        self.best_pipeline.__source__ = self.pipeline.__source__
        if isinstance(self.pipeline, dspy.Module):
            self.prompt_prefix = self.prompt_prefix_dspy
            self.prompt_mid = self.prompt_mid_dspy
            self.prompt_suffix = self.prompt_suffix_dspy
        elif isinstance(self.pipeline, Pipeline):
            self.prompt_prefix = self.prompt_prefix_textgrad
            self.prompt_mid = self.prompt_mid_textgrad
            self.prompt_suffix = self.prompt_suffix_textgrad
        else:
            raise ValueError("PipelineOptimizer only supports TextGrad Pipeline and DSPy Module classes.")
        self.prompt = self.prompt_prefix + self.pipeline.task_description + self.prompt_mid + self.task_description + self.prompt_suffix
        self.pipeline_description = self.pipeline.task_description
        self.fields = {"pipeline_code": None}
        self.formatted_llm_call = FormattedLLMCall(engine=self.engine,
                                                    format_string=self.prompt,
                                                    fields=self.fields,
                                                    system_prompt="")
    
    def step(self):
        class_name = type(self.pipeline).__name__
        inputs = {"pipeline_code": Variable(self.pipeline.__source__, requires_grad=False, role_description="pipeline code for the task")}
        optimized_pipeline = self.formatted_llm_call(inputs=inputs,
                                       response_role_description=f"optimized pipeline code for the task").value
        match = re.search(r"```python(.*?)```", optimized_pipeline, re.DOTALL)
        if match:
            optimized_pipeline = match.group(1).strip() 
        assert class_name in optimized_pipeline, f"Expected the optimized pipeline to contain the class name {class_name}, got: {optimized_pipeline}"
        
        try:
            exec(optimized_pipeline, globals())
        except Exception as e:
            logger.error(f"Error executing the optimized pipeline code: {e}")
            print(f"Error executing the optimized pipeline code: {optimized_pipeline}")
            raise e
        class_type = globals()[class_name]
        class_type.__source__ = optimized_pipeline
        patch_class_source(class_type)
        self.pipeline = class_type(engine=self.pipeline_engine) if self.pipeline_engine is not None else class_type()
        self.parameters = self.pipeline.parameters() if hasattr(self.pipeline, "parameters") else []
        self.pipeline.__source__ = optimized_pipeline
        self.pipeline.task_description = self.pipeline_description

class MetaStructureOptimizer:
    """
    MetaStructureOptimizer is used to 
    It generates integrated optimizer by calling an LLM, evaluates the modified code on a validation dataset, and retains the version with the highest score.

    Usage Example:
    --------------
    meta_optimizer = MetaStructureOptimizer(engine_name="claude-3-5-sonnet-20241022", epoch=3)
    optimized_optimizer_class = meta_optimizer.optimize(dataset_name, optimizer_init=tg.TextualGradientDescent)
    # Finally, optimized_optimizer_class is the potentially improved version of the TGD class.
    # You can initialize it as before:
    final_optimizer = optimized_optimizer_class(...)
    """

    def __init__(
        self,
        engine: str = "claude-3-5-sonnet-20241022",
        epoch: int = 3
    ):
        """
        :param engine_name: The name of the engine to use for calling the LLM, e.g., "gpt-4"
        :param epoch: The number of attempts to propose structural modifications
        """
        self.epoch = epoch
        self.engine = validate_engine_or_get_default(engine)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.save_dir = os.path.join("meta_optimization", f"{timestamp}")

    def run_eval(self, dataset, optimizer_class) -> float:
        """
        Evaluates the given optimizer_class on the dataloader by running solution_optimization.py
        and captures the score from stdout.

        Assumes that solution_optimization.py accepts two arguments:
          1) --dataset=...
          2) --optimizer_class=ClassName
        and prints the score directly to stdout (as a single line).

        :param dataloader: Identifier for the validation dataset to pass to solution_optimization.py
        :param optimizer_class: The optimizer class to evaluate
        :return: The evaluation score as a float
        """
        if hasattr(optimizer_class, "__score__"):
            return optimizer_class.__score__
        
        if "_dspy" in dataset:
            dataset = dataset.replace("_dspy", "")
            return run_prompt_optimization_dspy(
                task=dataset,
                optimizer_cls=optimizer_class, 
                max_epochs=3,
                num_threads=128
            )
            
        return run_prompt_optimization(
                task=dataset,
                optimizer_cls=optimizer_class, 
                max_epochs=2,
                num_threads=128
        )
    
    def optimize(self, dataset : str, optimizers : Union[List[Type[Optimizer]], Type[Optimizer]]) -> Type[Optimizer]: 
        """
        Uses the given initial optimizer classes and attempts to integrate them wisely using an LLM. 
        It employs Beam Search to explore multiple candidate modifications and retains the best one with the highest score.

        :param dataset: Identifier for the validation dataset to pass to solution_optimization.py
        :param optimizers: The initial optimizer classes to start optimization from
        :param beam_size: Number of candidate optimizers to keep at each iteration
        :return: The optimized optimizer class with the highest evaluation score
        """
        # Retrieve the source code of the initial class
        if not isinstance(optimizers, list):
            optimizers = [optimizers]
        
        best_score = 0
        for optimizer in optimizers:
            score = self.run_eval(dataset, optimizer)
            if score > best_score:
                best_score = score
            
        best_code = ""
        
        with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
            print(f"[MetaOptimizer] Initial score: {best_score}")

        optimizers_code = []
        for optimizer in optimizers:
            try:
                optimizer_code = inspect.getsource(optimizer)
            except:
                optimizer_code = optimizer.__source__
            optimizers_code.append(optimizer_code)
        optimizer_prompt = "# Reference optimizers code\n"
        for idx, code in enumerate(optimizers_code, 1):
            optimizer_prompt += f"===== Optimizer {idx} Source Code =====\n\n{code}\n"
        
        for iteration in range(1, self.epoch + 1):
            with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                print(f"[MetaOptimizer] ===== Iteration {iteration}/{self.epoch} =====")
            
            if best_code is not None:
                optimizer_prompt += f"We have already found a better optimizer before, and you can work on it to improve it further."
                optimizer_prompt += f"===== Best Current Optimizer Code =====\n{best_code}\n"
                
            prompt = f"""
# Task Requirement

A TextGrad optimizer optimizes a TextGrad pipeline so that the pipeline can generate better outputs based on inputs.
The structure and prompts of current optimizers are fixed, and you will be given the source code of some optimizers.
Your task is to propose an improved optimizer code to better optimize the pipeline.
This can be achieved by integrating the reference codes of the given different optimizers and merging them into a new optimizer.

# Task Details

You will be provided with implementations of several optimizers, each annotated with their respective purposes. 
Carefully read through their functions and implementation details. Your task is to integrate the different implementation approaches to provide a more optimized solution.
In this context, the step() function refers to the process of performing a single optimization step. 
You may notice that different optimizers are suitable for different purposes and should be applied in a specific order. 
For example, if the pipeline aims to optimize the structure, this optimization will overwrite the prompts of each previously optimized component, so the structure optimization should be executed first. 
Your implementation of the step() function should take the order into account, and each call to the step() function should only optimize a single aspect of the pipeline because the gradient context is not reusable.
Therefore, you need to implement a logic so that the optimizer can use different optimizing strategies in a sequential manner, with each strategy being applied {self.epoch} times before moving to the next one.

{optimizer_prompt}

# Code Reminder

You should include the following necessary imports at the beginning of the code:
import inspect
import copy
from typing import Type, List, Union
from collections import defaultdict
from textgrad.variable import Variable
from textgrad import logger
from textgrad.engine import EngineLM
from textgrad.optimizer.optimizer import Optimizer, get_gradient_and_context_text
from textgrad.model import Pipeline
from textgrad.autograd import FormattedLLMCall
from textgrad.config import validate_engine_or_get_default
from textgrad.optimizer.optimizer_prompts import construct_tgd_prompt, OPTIMIZER_SYSTEM_PROMPT, PIPELINE_SYSTEM_PREFIX, PIPELINE_SYSTEM_SUFFIX

# Note

You are required to build on one of the existing optimizers and improve it by integrating features from the others, instead of starting from scratch.
You should only include the ImprovedOptimizer (inherited exactly from Optimizer) class in the code, and no other classes or functions.
You should implement all the necessary functions and attributes in the ImprovedOptimizer class to ensure that the code can be executed without errors.
You should not modify input signatures of the __init__ and step functions when implementing the ImprovedOptimizer class.

Please output the complete improved Python code, and make sure to call the improved class 'ImprovedOptimizer'; remember to also include all necessary attributes of the class so that the code can be executed without errors.
Do not include any additional comments or unnecessary text in the output.
""" 
            
            optimized_code = self.engine(prompt, system_prompt="")
            
            try:
                code = optimized_code
                match = re.search(r"```python\s+(.*?)\s+```", code, re.DOTALL)
                if match:
                    code = match.group(1)
                try:
                    exec(code, globals())
                except Exception as e:
                    print(f"Error executing code: {e}")
                    print(f"Code content:\n{code}")
                    traceback.print_exc()
                    exit(1)
                
                proposed_class_name = "ImprovedOptimizer"
                proposed_class = globals().get(proposed_class_name, None)
                
                if not proposed_class:
                    with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                        print(f"[MetaOptimizer] Could not find '{proposed_class_name}' in the rewritten code. Skipping.")
                        print(f"[MetaOptimizer] Rewritten code:\n{optimized_code}")
                    continue
                
                os.makedirs(self.save_dir, exist_ok=True)
                code_filename = os.path.join(self.save_dir, f"optimized_code_iter_{iteration}.py")
                with open(code_filename, "w", encoding="utf-8") as f:
                    f.write(code)
                with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                    print(f"[MetaOptimizer] Saved optimized code to {code_filename}")
                
                # Evaluate the new class's performance
                new_score = self.run_eval(dataset, proposed_class)
                with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                    print(f"[MetaOptimizer] Optimized optimizer score: {new_score}")
                
                if new_score > best_score:
                    best_score = new_score
                    best_code = code
                    with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                        print(f"[MetaOptimizer] New best score: {best_score}")
            except Exception as e:
                with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                    print(f"[MetaOptimizer] Error processing candidate {idx}: {e}")
        
        # Execute the best_code in the global namespace so that the user can access the optimized class directly
        final_global_env = globals()
        try:
            exec(best_code, final_global_env)
        except Exception as e:
            raise RuntimeError(f"Failed to execute the best optimized code. Reason: {e}")
        
        # Retrieve the final optimized class from the global environment
        final_class = final_global_env.get("ImprovedOptimizer", None)
        
        if not final_class:
            raise ValueError(
                "The optimized code does not contain ImprovedOptimizer class! "
                "Please check if the LLM preserved the original class name or provided an alternative."
            )
        
        with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
            print(f"[MetaOptimizer] Best optimized version score: {best_score}")
        final_code_filename = os.path.join(self.save_dir, f"final_optimized_code.py")
        with open(final_code_filename, "w", encoding="utf-8") as f:
            f.write(best_code)
        final_class.__source__ = best_code
        final_class.__score__ = best_score
        return final_class


class MetaContentOptimizer:
    """
    MetaContentOptimizer is used to 
    It generates integrated optimizer by calling an LLM, evaluates the modified code on a validation dataset, and retains the version with the highest score.

    Usage Example:
    --------------
    meta_optimizer = MetaContentOptimizer(engine_name="claude-3-5-sonnet-20241022", epoch=3)
    optimized_optimizer_class = meta_optimizer.optimize(dataset_name, optimizer_init=tg.TextualGradientDescent)
    # Finally, optimized_optimizer_class is the potentially improved version of the TGD class.
    # You can initialize it as before:
    final_optimizer = optimized_optimizer_class(...)
    """

    def __init__(
        self,
        engine: str = "claude-3-5-sonnet-20241022",
        epoch: int = 3
    ):
        """
        :param engine_name: The name of the engine to use for calling the LLM, e.g., "gpt-4"
        :param epoch: The number of attempts to propose structural modifications
        """
        self.epoch = epoch
        self.engine = validate_engine_or_get_default(engine)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.save_dir = os.path.join("meta_optimization", f"{timestamp}")

    def run_eval(self, dataset, optimizer_class, type='textgrad') -> float:
        """
        Evaluates the given optimizer_class on the dataloader by running solution_optimization.py
        and captures the score from stdout.

        Assumes that solution_optimization.py accepts two arguments:
          1) --dataset=...
          2) --optimizer_class=ClassName
        and prints the score directly to stdout (as a single line).

        :param dataloader: Identifier for the validation dataset to pass to solution_optimization.py
        :param optimizer_class: The optimizer class to evaluate
        :return: The evaluation score as a float
        """
        
        if "_dspy" in dataset:
            dataset = dataset.replace("_dspy", "")
            return run_prompt_optimization_dspy(
                task=dataset,
                optimizer_cls=optimizer_class, 
                max_epochs=3,
                num_threads=128
            )
            
        return run_prompt_optimization(
            task=dataset,
            optimizer_cls=optimizer_class, 
            max_epochs=2,
            num_threads=128
        )
    
    def optimize(self, dataset : str, optimizer : Type[Optimizer]) -> Type[Optimizer]: 
        """
        Uses the given initial optimizer classes and attempts to integrate them wisely using an LLM. 
        It employs Beam Search to explore multiple candidate modifications and retains the best one with the highest score.

        :param dataset: Identifier for the validation dataset to pass to solution_optimization.py
        :param optimizers: The initial optimizer classes to start optimization from
        :param beam_size: Number of candidate optimizers to keep at each iteration
        :return: The optimized optimizer class with the highest evaluation score
        """

        best_score = self.run_eval(dataset, optimizer)
        best_code = inspect.getsource(optimizer)
        
        example_set, _,_,_ = load_task(dataset, evaluation_api="gpt-4o-mini")
        
        with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
            print(f"[MetaOptimizer] Initial score: {best_score}")
        optimizer_type = optimizer.optimizer_type
        optimizer_prompt = optimizer.task_description
        optimizer_source_code = inspect.getsource(optimizer)
        optimizer_class_name = optimizer.__name__
        
        for iteration in range(1, self.epoch + 1):
            with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                print(f"[MetaOptimizer] ===== Iteration {iteration}/{self.epoch} =====")
            index = random.randint(0, len(example_set) - 1)
            example_input = example_set[index]
                
            prompt = f"""
# Task Requirement

A TextGrad optimizer optimizes a TextGrad pipeline so that the pipeline can generate better outputs based on inputs.
A TextGrad pipeline consists of several agents, each of which has a specific role in the optimization process, which is defined by different prompts.
You will be given a general task description of an optimizer and the specific task the pipeline aims to solve. 
Your task is to propose an improved optimizer task description so that the optimizer can better optimize the pipeline for the given task.

# Optimizer Code
Here is the source code of the optimizer: (just for reference)
{optimizer_source_code}

# The task of the optimizer

Specifically, the pipeline aims to solve this kind of question: {example_set.get_question_type()}.
An example of the task is provided here:

Question: {example_input[0]}
Answer: {example_input[1]}

The LLM optimizer wants to improve a LLM pipeline to solve such kind of problems.

# Current Task Description
Here is the current task description of the optimizer, which you can improve:
{optimizer_prompt}

# Your task
You should identify what the optimizer should pay attention to in order to improve the {optimizer_type} of the pipeline for solving the given task.

Conduct a detailed analysis of the given example, and respond in the following format:
{"```json{"}
"improved_task_description": "...", # Your improved task description for the optimizer
{"}```"}
""" 
            
            optimized_response = self.engine(prompt, system_prompt="")
            
            try:
                json_match = re.search(r'```json(.*?)```', optimized_response, re.DOTALL)
                if json_match:
                    optimized_response = json_match.group(1).replace("\n", "").replace("\t", "")
                optimized_response = json.loads(optimized_response)["improved_task_description"]
                
                proposed_class_name = "Improved"+optimizer_class_name
                updated_source = re.sub(
                    r'(?<=task_description\s=\s)(.*)',
                    f'"{optimized_response}"',
                    optimizer_source_code
                )
                updated_source = re.sub(
                    f'class\s{optimizer_class_name}',
                    f'class {proposed_class_name}',
                    updated_source
                )
                
                try:
                    exec(updated_source, globals())
                except Exception as e:
                    print(f"Error executing code: {e}")
                    print(f"Code content:\n{updated_source}")
                    traceback.print_exc()
                
                proposed_class = globals().get(proposed_class_name, None)
                if not proposed_class:
                    with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                        print(f"[MetaOptimizer] Could not find '{proposed_class_name}' in the rewritten code. Skipping.")
                        print(f"[MetaOptimizer] Rewritten code:\n{updated_source}")
                    continue
                
                os.makedirs(self.save_dir, exist_ok=True)
                code_filename = os.path.join(self.save_dir, f"optimized_code_iter_{iteration}.py")
                with open(code_filename, "w", encoding="utf-8") as f:
                    f.write(updated_source)
                with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                    print(f"[MetaOptimizer] Saved optimized code to {code_filename}")
                
                # Evaluate the new class's performance
                new_score = self.run_eval(dataset, proposed_class)
                with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                    print(f"[MetaOptimizer] Optimized optimizer score: {new_score}")
                
                if new_score > best_score:
                    best_score = new_score
                    best_code = updated_source
                    optimizer_prompt = optimized_response
                    with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                        print(f"[MetaOptimizer] New best score: {best_score}")
            except Exception as e:
                with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                    print(f"[MetaOptimizer] Error processing candidate: {e}")
                    print(f"[MetaOptimizer] Optimized response:\n{optimized_response}")
                traceback.print_exc()
        
        # Execute the best_code in the global namespace so that the user can access the optimized class directly
        try:
            exec(best_code, globals())
        except Exception as e:
            raise RuntimeError(f"Failed to execute the best optimized code. Reason: {e}")
        
        # Retrieve the final optimized class from the global environment
        final_class = globals().get("Improved"+optimizer_class_name, None)
        
        if not final_class:
            with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                print(f"Optimized code:\n{best_code}")
            raise ValueError(
                f"The optimized code does not contain Improved{optimizer_class_name} class! "
                "Please check if the LLM preserved the original class name or provided an alternative."
            )
        
        with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
            print(f"[MetaOptimizer] Best optimized version score: {best_score}")
        final_code_filename = os.path.join(self.save_dir, f"final_optimized_code.py")
        with open(final_code_filename, "w", encoding="utf-8") as f:
            f.write(best_code)
        final_class.__source__ = best_code
        final_class.__score__ = best_score
        return final_class

class MetaOptimizer:
    """
    MetaOptimizer is used to 
    It generates integrated optimizer by calling an LLM, evaluates the modified code on a validation dataset, and retains the version with the highest score.

    Usage Example:
    --------------
    meta_optimizer = MetaOptimizer(engine_name="claude-3-5-sonnet-20241022", epoch=3)
    optimized_optimizer_class = meta_optimizer.optimize(dataset_name, optimizer_init=tg.TextualGradientDescent)
    # Finally, optimized_optimizer_class is the potentially improved version of the TGD class.
    # You can initialize it as before:
    final_optimizer = optimized_optimizer_class(...)
    """

    def __init__(
        self,
        engine: str = "claude-3-5-sonnet-20241022",
        run_content_optimization: bool = True,
        run_structure_optimization: bool = True,
        epoch: int = 3,
    ):  
        """
        :param engine_name: The name of the engine to use for calling the LLM, e.g., "gpt-4"
        :param epoch: The number of attempts to propose structural modifications
        """
        self.epoch = epoch
        self.run_content_optimization = run_content_optimization
        self.run_structure_optimization = run_structure_optimization
        self.engine = validate_engine_or_get_default(engine)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.save_dir = os.path.join("meta_optimization", f"{timestamp}")
        if self.run_content_optimization:
            self.content_optimizer = MetaContentOptimizer(engine=engine, epoch=epoch)
        if self.run_structure_optimization:
            self.structure_optimizer = MetaStructureOptimizer(engine=engine, epoch=epoch)
        
    def optimize(self, dataset : str, optimizers : Union[Type[Optimizer], List[Type[Optimizer]]]) -> Type[Optimizer]: 
        """
        Uses the given initial optimizer classes and attempts to integrate them wisely using an LLM. 
        It employs Beam Search to explore multiple candidate modifications and retains the best one with the highest score.

        :param dataset: Identifier for the validation dataset to pass to solution_optimization.py
        :param optimizers: The initial optimizer classes to start optimization from
        :param beam_size: Number of candidate optimizers to keep at each iteration
        :return: The optimized optimizer class with the highest evaluation score
        """
        if not isinstance(optimizers, list):
            optimizers = [optimizers]
        
        best_score = 0
        best_code = None
        
        optimized_optimizers = []
        # first, we optimize the content of the optimizer
        for optimizer in optimizers:
            if self.run_content_optimization:
                with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
                    print(f"\033[91m[MetaOptimizer] Optimizing content of {optimizer.__name__}\033[0m")
                optimized_optimizer = self.content_optimizer.optimize(dataset, optimizer)
                optimized_optimizers.append(optimized_optimizer)
            else:
                optimized_optimizers.append(optimizer)
        
        # then, we optimize the structure of the optimizer
        with redirect_stdout_to_file_and_stdout(os.path.join(self.save_dir, "meta_optimizer.log")):
            print(f"\033[91m[MetaOptimizer] Optimizing structure of the optimizers\033[0m")
        if self.run_structure_optimization:
            final_optimizer = self.structure_optimizer.optimize(dataset, optimized_optimizers)
        else:
            final_optimizer = optimized_optimizers[0]
            
        return final_optimizer