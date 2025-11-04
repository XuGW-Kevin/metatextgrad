from .mmlu import MMLU, MMLUInstanceDataset
from .base import Dataset, DataLoader
from .leetcode import LeetCodeHardEval

from typing import Tuple, Callable
from textgrad import Variable
from textgrad.engine import EngineLM

AVAILABLE_DATASETS = [
    "BBH_object_counting",
    "BBH_word_sorting",
    "GSM8K_DSPy",
    "GSMHardV2",
    "MATH500",
    "AIME",
    "GPQA_diamond",
    "MMLU_machine_learning",
]

AVAILABLE_INSTANCE_DATASETS = [
    "MMLU_machine_learning",
    "MMLU_college_physics",
    "GPQA_diamond",
    "LeetCodeHardEval"
]

def load_task(task_name: str, evaluation_api: EngineLM, *args, **kwargs) -> Tuple[Dataset, Dataset, Callable]:
    """
    Args:
        task_name: the name of the task to evaluate
        evaluation_api: the engine to use for evaluation, if needed
    """
    if "object_counting" in task_name:
        from textgrad.loss import MultiFieldTokenParsedEvaluation
        from .big_bench_hard import BigBenchHard
        task_name = task_name[4:]
        train_set = BigBenchHard(task_name, split="train", *args, **kwargs)
        val_set = BigBenchHard(task_name, split="val", *args, **kwargs)
        test_set = BigBenchHard(task_name, split="test", *args, **kwargs)
        role_descriptions = [
            "Question for the task",
            "Ground truth answer",
            "Reasoning and prediction from the language model"
        ]
        evaluation_instruction = "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
        eval_instruction = Variable(evaluation_instruction, requires_grad=False, role_description="evaluation instruction for the task")
        eval_fn = MultiFieldTokenParsedEvaluation(
            eval_instruction,
            engine=evaluation_api,
            role_descriptions=role_descriptions,
            parse_tags=["<ACCURACY>", "</ACCURACY>"]
        )
        return train_set, val_set, test_set, eval_fn
    
    elif "BBH" in task_name:
        from textgrad.loss import MultiFieldTokenParsedEvaluation
        from .big_bench_hard import BigBenchHard
        task_name = task_name[4:]
        train_set = BigBenchHard(task_name, split="train", *args, **kwargs)
        val_set = BigBenchHard(task_name, split="val", *args, **kwargs)
        test_set = BigBenchHard(task_name, split="test", *args, **kwargs)
        role_descriptions = [
            "Question for the task",
            "Ground truth answer",
            "Reasoning and prediction from the language model"
        ]
        
        evaluation_instruction = "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
        eval_instruction = Variable(evaluation_instruction, requires_grad=False, role_description="evaluation instruction for the task")
        eval_fn = MultiFieldTokenParsedEvaluation(
            eval_instruction,
            engine=evaluation_api,
            role_descriptions=role_descriptions,
            parse_tags=["<ACCURACY>", "</ACCURACY>"]
        )
        
        return train_set, val_set, test_set, eval_fn
    
    elif "GSM" in task_name:
        from textgrad.tasks.gsm8k import GSM8K_DSPy, GSMHardV2
        from textgrad.loss import MultiFieldTokenParsedEvaluation
        # Should we do train/test like this?
        if task_name == "GSM8K_DSPy":
            train_set = GSM8K_DSPy(split="train", *args, **kwargs)
            val_set = GSM8K_DSPy(split="val", *args, **kwargs)
            test_set = GSM8K_DSPy(split="test", *args, **kwargs)
        elif task_name == "GSMHardV2":
            train_set = GSMHardV2(split="train", *args, **kwargs)
            val_set = GSMHardV2(split="val", *args, **kwargs)
            test_set = GSMHardV2(split="test", *args, **kwargs)
        else:
            raise ValueError(f"Task {task_name} not found.")
        # role_descriptions = [
        #     "Question for the task",
        #     "Ground truth answer",
        #     "Reasoning and prediction from the language model"
        # ]
        # evaluation_instruction = "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
        # eval_instruction = Variable(evaluation_instruction, requires_grad=False, role_description="evaluation instruction for the task")
        # eval_fn = MultiFieldTokenParsedEvaluation(
        #     eval_instruction,
        #     engine=evaluation_api,
        #     role_descriptions=role_descriptions,
        #     parse_tags=["<ACCURACY>", "</ACCURACY>"]
        # )
        from .big_bench_hard import string_based_equality_fn
        from textgrad.autograd.string_based_ops import StringBasedFunction
        fn_purpose = "The runtime of string-based function that checks if the prediction is correct."
        eval_fn = StringBasedFunction(string_based_equality_fn, function_purpose=fn_purpose)
        return train_set, val_set, test_set, eval_fn
    elif task_name == "MATH500":
        from textgrad.loss import MultiFieldTokenParsedEvaluation
        from .math500 import MATH500
        train_set = MATH500(split="train", *args, **kwargs)
        val_set = MATH500(split="val", *args, **kwargs)
        test_set = MATH500(split="test", *args, **kwargs)
        role_descriptions = [
            "Question for the task",
            "Ground truth answer",
            "Reasoning and prediction from the language model"
        ]
        
        evaluation_instruction = "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
        eval_instruction = Variable(evaluation_instruction, requires_grad=False, role_description="evaluation instruction for the task")
        eval_fn = MultiFieldTokenParsedEvaluation(
            eval_instruction,
            engine=evaluation_api,
            role_descriptions=role_descriptions,
            parse_tags=["<ACCURACY>", "</ACCURACY>"]
        )
        return train_set, val_set, test_set, eval_fn
    elif task_name == "AIME":
        from textgrad.loss import MultiFieldTokenParsedEvaluation
        from .aime import AIME
        train_set = AIME(split="train", *args, **kwargs)
        val_set = AIME(split="val", *args, **kwargs)
        test_set = AIME(split="test", *args, **kwargs)
        role_descriptions = [
            "Question for the task",
            "Ground truth answer",
            "Reasoning and prediction from the language model"
        ]
        
        evaluation_instruction = "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
        eval_instruction = Variable(evaluation_instruction, requires_grad=False, role_description="evaluation instruction for the task")
        eval_fn = MultiFieldTokenParsedEvaluation(
            eval_instruction,
            engine=evaluation_api,
            role_descriptions=role_descriptions,
            parse_tags=["<ACCURACY>", "</ACCURACY>"]
        )
        return train_set, val_set, test_set, eval_fn
    elif task_name == "MMLUs":
        from .mmlu import MMLUDatasets
        from textgrad.loss import MultiFieldTokenParsedEvaluation
        train_set = MMLUDatasets(split="train", *args, **kwargs)
        val_set = MMLUDatasets(split="validation", *args, **kwargs)
        test_set = MMLUDatasets(split="test", *args, **kwargs)
        # role_descriptions = [
        #     "Question for the task",
        #     "Ground truth answer",
        #     "Reasoning and prediction from the language model"
        # ]
        # evaluation_instruction = "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
        # eval_instruction = Variable(evaluation_instruction, requires_grad=False, role_description="evaluation instruction for the task")
        # eval_fn = MultiFieldTokenParsedEvaluation(
        #     eval_instruction,
        #     engine=evaluation_api,
        #     role_descriptions=role_descriptions,
        #     parse_tags=["<ACCURACY>", "</ACCURACY>"]
        # )
        from .mmlu import eval_string_based_var
        from textgrad.autograd.string_based_ops import StringBasedFunction
        fn_purpose = "The runtime of string-based function that checks if the prediction is correct."
        eval_fn = StringBasedFunction(eval_string_based_var, function_purpose=fn_purpose)
        return train_set, val_set, test_set, eval_fn
    elif "MMLU" in task_name:
        from .mmlu import MMLUDataset
        from textgrad.loss import MultiFieldTokenParsedEvaluation
        # Should we do train/test like this?
        subset = task_name[5:]
        train_set = MMLUDataset(subset, split="train", *args, **kwargs)
        val_set = MMLUDataset(subset, split="validation", *args, **kwargs)
        test_set = MMLUDataset(subset, split="test", *args, **kwargs)
        # role_descriptions = [
        #     "Question for the task",
        #     "Ground truth answer",
        #     "Reasoning and prediction from the language model"
        # ]
        # evaluation_instruction = "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
        # eval_instruction = Variable(evaluation_instruction, requires_grad=False, role_description="evaluation instruction for the task")
        # eval_fn = MultiFieldTokenParsedEvaluation(
        #     eval_instruction,
        #     engine=evaluation_api,
        #     role_descriptions=role_descriptions,
        #     parse_tags=["<ACCURACY>", "</ACCURACY>"]
        # )
        from .mmlu import eval_string_based_var
        from textgrad.autograd.string_based_ops import StringBasedFunction
        fn_purpose = "The runtime of string-based function that checks if the prediction is correct."
        eval_fn = StringBasedFunction(eval_string_based_var, function_purpose=fn_purpose)
        return train_set, val_set, test_set, eval_fn
    elif "GPQA" in task_name:
        from .gpqa import GPQADataset
        from textgrad.loss import MultiFieldTokenParsedEvaluation
        subset = task_name.lower()
        train_set = GPQADataset(subset, split="train", *args, **kwargs)
        val_set = GPQADataset(subset, split="validation", *args, **kwargs)
        test_set = GPQADataset(subset, split="test", *args, **kwargs)
        # role_descriptions = [
        #     "Question for the task",
        #     "Ground truth answer",
        #     "Reasoning and prediction from the language model"
        # ]
        # evaluation_instruction = "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
        # eval_instruction = Variable(evaluation_instruction, requires_grad=False, role_description="evaluation instruction for the task")
        # eval_fn = MultiFieldTokenParsedEvaluation(
        #     eval_instruction,
        #     engine=evaluation_api,
        #     role_descriptions=role_descriptions,
        #     parse_tags=["<ACCURACY>", "</ACCURACY>"]
        # )
        from .mmlu import eval_string_based_var
        from textgrad.autograd.string_based_ops import StringBasedFunction
        fn_purpose = "The runtime of string-based function that checks if the prediction is correct."
        eval_fn = StringBasedFunction(eval_string_based_var, function_purpose=fn_purpose)
        return train_set, val_set, test_set, eval_fn
    else:
        raise ValueError(f"Task {task_name} not found.")


def load_instance_task(task_name: str, evaluation_api: EngineLM, *args, **kwargs):
    if "MMLU_" in task_name:
        subset = task_name[5:]
        test_set = MMLUInstanceDataset(evaluation_api=evaluation_api, subset=subset, split="test", *args, **kwargs)
        return test_set
    elif "GPQA" in task_name:
        from .gpqa import GPQAInstanceDataset
        test_set = GPQAInstanceDataset(evaluation_api=evaluation_api, subset=task_name.lower(), *args, **kwargs)
        return test_set
    elif task_name in ["LeetCodeHardEval"]:
        dataset = LeetCodeHardEval()
        return dataset
    else:
        raise ValueError(f"Instance task {task_name} not found.")