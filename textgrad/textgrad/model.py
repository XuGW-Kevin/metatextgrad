from typing import Union
import json
from textgrad.variable import Variable
from textgrad.autograd import LLMCall
from textgrad.autograd.function import Module
from textgrad.engine import EngineLM, get_engine
from .config import SingletonBackwardEngine
import copy

class BlackboxLLM(Module):
    def __init__(self, engine: Union[EngineLM, str] = None, system_prompt: Union[Variable, str] = None, role_description: str = None):
        """
        Initialize the LLM module.

        :param engine: The language model engine to use.
        :type engine: EngineLM
        :param system_prompt: The system prompt variable, defaults to None.
        :type system_prompt: Variable, optional
        """
        if ((engine is None) and (SingletonBackwardEngine().get_engine() is None)):
            raise Exception("No engine provided. Either provide an engine as the argument to this call, or use `textgrad.set_backward_engine(engine)` to set the backward engine.")
        elif engine is None:
            engine = SingletonBackwardEngine().get_engine()
        if isinstance(engine, str):
            engine = get_engine(engine)
        self.engine = engine
        if isinstance(system_prompt, str):
            if role_description is None:
                role_description = "system prompt for the language model"
            system_prompt = Variable(system_prompt, requires_grad=False, role_description=role_description)
        self.system_prompt = system_prompt
        self.llm_call = LLMCall(self.engine, self.system_prompt)

    def parameters(self):
        """
        Get the parameters of the blackbox LLM.

        :return: A list of parameters.
        :rtype: list
        """
        params = []
        if self.system_prompt:
            params.append(self.system_prompt)
        return params

    def forward(self, x: Variable) -> Variable:
        """
        Perform an LLM call.

        :param x: The input variable.
        :type x: Variable
        :return: The output variable.
        :rtype: Variable
        """
        return self.llm_call(x)
    
    def state_dict(self):
        state_dict = {}
        if self.system_prompt:
            state_dict = {
                "role_description": self.system_prompt.get_role_description(),
                "value": self.system_prompt.value
            }
        return state_dict
    
    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result  
        
        for k, v in self.__dict__.items():
            if k == 'engine':
                setattr(result, k, v) 
            else:
                try:
                    setattr(result, k, copy.deepcopy(v, memo))
                except Exception as e:
                    print(f"Could not deepcopy {k}")
                    setattr(result, k, v)  

        return result

class Pipeline(Module):

    def __init__(self, engine: Union[EngineLM, str] = None, path=None):
        if ((engine is None) and (SingletonBackwardEngine().get_engine() is None)):
            raise Exception("No engine provided. Either provide an engine as the argument to this call, or use `textgrad.set_backward_engine(engine)` to set the backward engine.")
        elif engine is None:
            engine = SingletonBackwardEngine().get_engine()
        if isinstance(engine, str):
            engine = get_engine(engine)
        self.engine = engine
        if path:
            self.load(path)
        
    def parameters(self):
        params = []
        for attr in dir(self):
            module = getattr(self, attr)
            if isinstance(module, Module):
                params.extend(module.parameters())
        return params

    def save(self, path):
        state_dict = {}
        for attr in dir(self):
            module = getattr(self, attr)
            if isinstance(module, Module):
                state_dict[attr] = module.state_dict()
        with open(path, "w") as f:
            json.dump(state_dict, f)

    def load(self, path):
        with open(path, "r") as f:
            state_dict = json.load(f)
        for attr, config in state_dict.items():
            value = config.get("value")
            role_description = config.get("role_description")
            print(f"Loading {attr} with role description: {role_description}")
            setattr(self, attr, BlackboxLLM(self.engine, value, role_description))

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result  
        
        for k, v in self.__dict__.items():
            if k == 'engine':
                setattr(result, k, v) 
            else:
                try:
                    setattr(result, k, copy.deepcopy(v, memo))
                except Exception as e:
                    print(f"Could not deepcopy {k}")
                    setattr(result, k, v)  

        return result