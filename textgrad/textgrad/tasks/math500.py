import os
from datasets import load_dataset
from .base import Dataset

class MATH500(Dataset):
    def __init__(self, root: str = None, split: str = "train", *args, **kwargs):
        """
        MATH500 dataset loader from Hugging Face.
        """
        if root is None:
            root = os.path.expanduser("~/.cache/textgrad")
        
        self.root = root
        self.split = split
        
        # Load dataset from test split
        full_data = load_dataset("di-zhang-fdu/MATH500", cache_dir=self.root, split="test")
        
        if split == "train":
            self.data = full_data.select(range(0, 50))
        elif split == "val":
            self.data = full_data.select(range(51, 200))
        elif split == "test":
            self.data = full_data.select(range(201, 500))
        else:
            raise ValueError("split must be one of ['train', 'val', 'test']")
    
    def __getitem__(self, index):
        row = self.data[index]
        question = row["problem"]
        answer = row["answer"]
        question_prompt = f"Question: {question}"
        return question_prompt, answer

    def __len__(self):
        return len(self.data)

    def get_task_description(self):
        return ("You will answer a mathematical reasoning question. Think step by step. "
                "The last line of your response should be of the following format: 'Answer: $VALUE' "
                "where VALUE is the required output format specified in the problem.")
        
    def get_question_type(self):
        return "mathematical reasoning question"
