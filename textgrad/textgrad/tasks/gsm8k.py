import platformdirs
import os
import urllib.request
import json
from .base import Dataset

class GSM8K(Dataset):
    def __init__(self, subset:str, root: str=None, split: str="train", *args, **kwargs):
        """
        GSM8K dataset from HF."""
        from datasets import load_dataset
        if root is None:
            root = platformdirs.user_cache_dir("textgrad")
            
        self.root = root
        self.subset = subset
        assert split in ["train", "val", "test"]
        if split == "test":
            self.data = load_dataset("gsm8k", subset, cache_dir=root, split="test[:300]")
        elif split == "val":
            # Split the training set into half. Let the second half be the training set.
            # Let the first 100 samples be the validation set.
            self.data = load_dataset("gsm8k", subset, cache_dir=root, split="train[:100]")
        elif split == "train":
            self.data = load_dataset("gsm8k", subset, cache_dir=root, split="train[100:]")
        self.split = split
    
    def __getitem__(self, index):
        row = self.data[index]
        question = row["question"]
        answer = row["answer"]
        question_prompt = f"Question: {question}"
        return question_prompt, answer

    def __len__(self):
        return len(self.data)

    def get_task_description(self):
        return "You will answer a mathemetical reasoning question. Think step by step. The last line of your response should be of the following format: 'Answer: $VALUE' where VALUE is a numerical value."


class GSMHardV2(Dataset):
    def __init__(self, root: str = None, split: str = "train", *args, **kwargs):
        """
        GSMHardV2 dataset loader.
        """
        if root is None:
            root = os.path.expanduser("~/.cache/textgrad")
        
        self.root = root
        self.split = split
        self.dataset_path = os.path.join(self.root, "gsmhardv2.jsonl")
        self.dataset_url = "https://github.com/reasoning-machines/pal/blob/main/datasets/gsmhardv2.jsonl?raw=true"
        
        # Download dataset if not available
        if not os.path.exists(self.dataset_path):
            os.makedirs(self.root, exist_ok=True)
            print(f"Downloading dataset from {self.dataset_url}...")
            urllib.request.urlretrieve(self.dataset_url, self.dataset_path)
        
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            self.data = [json.loads(line) for line in f]
        
        # Split dataset
        total_samples = len(self.data)
        if split == "test":
            self.data = self.data[150:250]
        elif split == "val":
            self.data = self.data[50:150]
        elif split == "train":
            self.data = self.data[:50]
        else:
            raise ValueError("split must be one of ['train', 'val', 'test']")
    
    def __getitem__(self, index):
        row = self.data[index]
        question = row["input"]
        answer = row["target"]
        question_prompt = f"Question: {question}"
        return question_prompt, answer

    def __len__(self):
        return len(self.data)

    def get_task_description(self):
        return "You will answer a mathematical reasoning question. Think step by step. The last line of your response should be of the following format: 'Answer: $VALUE' where VALUE is a numerical value. Round the answer to the nearest integer."

    
class GSM8K_DSPy(GSM8K):
    def __init__(self, root:str=None, split: str="train"):
        """DSPy splits for the GSM8K dataset."""
        import tqdm
        import random
        from datasets import load_dataset
        if root is None:
            root = platformdirs.user_cache_dir("textgrad")
            
        dataset = load_dataset("gsm8k", 'main', cache_dir=root)
        hf_official_train = dataset['train']
        hf_official_test = dataset['test']
        official_train = []
        official_test = []
        for example in tqdm.tqdm(hf_official_train):
            question = example['question']
            answer = example['answer'].strip().split()
            assert answer[-2] == '####'
            
            gold_reasoning = ' '.join(answer[:-2])
            answer = str(int(answer[-1].replace(',', '')))
            official_train.append(dict(question=question, gold_reasoning=gold_reasoning, answer=answer))

        for example in tqdm.tqdm(hf_official_test):
            question = example['question']
            answer = example['answer'].strip().split()
            assert answer[-2] == '####'
            
            gold_reasoning = ' '.join(answer[:-2])
            answer = str(int(answer[-1].replace(',', '')))
            official_test.append(dict(question=question, gold_reasoning=gold_reasoning, answer=answer))

        rng = random.Random(0)
        rng.shuffle(official_train)
        rng = random.Random(0)
        rng.shuffle(official_test)
        trainset = official_train[:200]
        devset = official_train[200:500]
        testset = official_test[:]
        if split == "train":
            self.data = trainset
        elif split == "val":
            self.data = devset
        elif split == "test":
            self.data = testset
