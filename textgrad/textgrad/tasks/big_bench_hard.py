import os
import json
import pandas as pd
import subprocess
import platformdirs
import numpy as np
import re
import textgrad as tg
from .base import Dataset

# The below metric is taken from DSPy for consistenc
# and modified to work with TG-graphs

def parse_integer_answer(answer: str, only_first_line: bool=False):
    try:
        if only_first_line:
            answer = answer.strip().split('\n')[0]
        answer = answer.strip()
        # Find all float numbers in the text
        floats = re.findall(r"[-+]?[0-9]*\.?[0-9]+", answer)
        if floats:
            try:
                answer = round(float(floats[-1]))
            except Exception as e:
                print(e)
                answer = 0
        else:
            answer = 0
    except (ValueError, IndexError):
        # print(answer)
        answer = 0
    
    return answer

def string_based_equality_fn(prediction: tg.Variable, ground_truth_answer: tg.Variable):
    return int(parse_integer_answer(str(prediction.value)) == int(parse_integer_answer(str(ground_truth_answer.value))))


class BigBenchHard(Dataset):
    def __init__(self, task_name: str, root: str=None, split: str="train", *args, **kwargs):
        """
        Tasks from BIG-Bench Hard
        <https://github.com/suzgunmirac/BIG-Bench-Hard>

        The train, val, test splits were constructed from  50/100/100 examples.

        Args:
            root (string): Root directory of the dataset
            split (string, optional): The dataset split, supports ``"train"`` (default), ``"val"`` and ``"test"``.
        """
        if root is None:
            root = platformdirs.user_cache_dir("textgrad")
        self.root = root
        self.split = split
        self.task_name = task_name
        self._check_or_download_dataset()
        assert split in ["train", "val", "test"]
        data_path = os.path.join(self.root, self.task_name, f"{split}.csv")
        self.data = pd.read_csv(data_path, index_col=0)
        self._task_description = "You will answer a reasoning question. Think step by step. The last line of your response should be of the following format: 'Answer: $VALUE' where VALUE is the answer to the question."
    
    def get_task_description(self):
        return self._task_description 
    
    def get_task_description_dspy(self):
        return "The task is a reasoning task. The model should think step by step to answer the question."
        if "dyck" in self.task_name:
            return "The task is BBH Dyck Languages. The model should complete the rest of the sequence, making sure that the parentheses are closed properly."
        elif "sort" in self.task_name:
            return "The task is BBH Word Sorting. The model should sort the words in the input sentence in alphabetical order."
        else:
            return "The task is a subtask of BBH. The model should think step by step to answer the question. "
       
    def _check_or_download_dataset(self):
        data_path = os.path.join(self.root, self.task_name, f"{self.split}.csv")
        if os.path.exists(data_path):
            return
    
        os.makedirs(os.path.join(self.root, self.task_name), exist_ok=True)
        # Download the dataset
        # Download from https://github.com/suzgunmirac/BIG-Bench-Hard/blob/main/bbh/[task_name].json
        # and save it to self.root
        subprocess.call(
            [
                "wget",
                f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/{self.task_name}.json",
                "-O",
                os.path.join(self.root, f"{self.task_name}.json")
            ]
        )
        # Separate to train, val, test
        data = json.load(open(os.path.join(self.root, f"{self.task_name}.json")))
        examples = data["examples"]
        if not "dyck" in self.task_name:
            train_examples = [{"x": ex["input"], "y": ex["target"]} for ex in examples[:50]]
            val_examples = [{"x": ex["input"], "y": ex["target"]} for ex in examples[50:150]]
            test_examples = [{"x": ex["input"], "y": ex["target"]} for ex in examples[150:]]
        else:
            train_examples = [{"x": ex["input"]+"Just give the rest of the sequence.", "y": ex["target"]} for ex in examples[:50]]
            val_examples = [{"x": ex["input"]+"Just give the rest of the sequence.", "y": ex["target"]} for ex in examples[50:150]]
            test_examples = [{"x": ex["input"]+"Just give the rest of the sequence.", "y": ex["target"]} for ex in examples[150:]]
        train_path = os.path.join(self.root, self.task_name, "train.csv")
        with open(train_path, "w") as f:
            pd.DataFrame(train_examples).to_csv(f)
        val_path = os.path.join(self.root, self.task_name, "val.csv")
        with open(val_path, "w") as f:
            pd.DataFrame(val_examples).to_csv(f)
        test_path = os.path.join(self.root, self.task_name, "test.csv")
        with open(test_path, "w") as f:
            pd.DataFrame(test_examples).to_csv(f)
        
    
    def __getitem__(self, index):
        row = self.data.iloc[index]
        if isinstance(row["y"], np.int64):
            row["y"] = int(row["y"])
        return row["x"], row["y"]
    
    def __len__(self):
        return len(self.data)
    
    def get_default_task_instruction(self):
        return self._task_description
    
    def get_question_type(self):
        return self.task_name
