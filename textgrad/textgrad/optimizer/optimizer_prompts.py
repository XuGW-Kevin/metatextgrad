GLOSSARY_TEXT = """
### Glossary of tags that will be sent to you:
# - <LM_SYSTEM_PROMPT>: The system prompt for the language model.
# - <LM_INPUT>: The input to the language model.
# - <LM_OUTPUT>: The output of the language model.
# - <FEEDBACK>: The feedback to the variable.
# - <CONVERSATION>: The conversation history.
# - <FOCUS>: The focus of the optimization.
# - <ROLE>: The role description of the variable."""

### Optimize Prompts

# System prompt to TGD
OPTIMIZER_SYSTEM_PROMPT = (
    "You will receive some feedback, and use the feedback to improve the variable. "
    "The feedback may be noisy, identify what is important and what is correct. "
    "Pay attention to the role description of the variable, and the context in which it is used. "
    "This is very important: You MUST give your response by sending the improved variable between {new_variable_start_tag} {{improved variable}} {new_variable_end_tag} tags. "
    "The text you send between the tags will directly replace the variable.\n\n"
    f"{GLOSSARY_TEXT}"
)

# TGD update instruction
TGD_PROMPT_PREFIX = (
    "Here is the role of the variable you will improve: <ROLE>{variable_desc}</ROLE>.\n\n"
    "The variable is the text within the following span: <VARIABLE> {variable_short} </VARIABLE>\n\n"
    "Here is the context and feedback we got for the variable:\n\n"
    "<CONTEXT>{variable_grad}</CONTEXT>\n\n"
    "Improve the variable ({variable_desc}) using the feedback provided in <FEEDBACK> tags.\n"
)

# If the gradients are in a multi-part container
TGD_MULTIPART_PROMPT_INIT = (
    "Here is the role of the variable you will improve: <ROLE>{variable_desc}</ROLE>.\n\n"
    "The variable is the text within the following span: <VARIABLE> {variable_short} </VARIABLE>\n\n"
    "Here is the context and feedback we got for the variable:\n\n"
)

TGD_MULTIPART_PROMPT_PREFIX = (
    "Improve the variable ({variable_desc}) using the feedback provided in <FEEDBACK> tags.\n"
)

TGD_PROMPT_SUFFIX  = (
    "Send the improved variable "
    "in the following format:\n\n{new_variable_start_tag}{{the improved variable}}{new_variable_end_tag}\n\n"
    "Send ONLY the improved variable between the <IMPROVED_VARIABLE> tags, and nothing else."
)

MOMENTUM_PROMPT_ADDITION = (
    "Here are the past iterations of this variable:\n\n"
    "<PAST_ITERATIONS>{past_values}</PAST_ITERATIONS>\n\n"
    "Similar feedbacks across different steps suggests that the modifications to the variable are insufficient." 
    "If this is the case, please make more significant changes to the variable.\n\n"
)

CONSTRAINT_PROMPT_ADDITION = (
    "You must follow the following constraints:\n\n"
    "<CONSTRAINTS>{constraint_text}</CONSTRAINTS>\n\n"
)

IN_CONTEXT_EXAMPLE_PROMPT_ADDITION = (
    "You must base on the following examples when modifying the {variable_desc}:\n\n"
    "<EXAMPLES>{in_context_examples}</EXAMPLES>\n\n"
)

PIPELINE_SYSTEM_PREFIX_TEXTGRAD =  f"""You are an expert code generator. The user needs a pipeline in Python using TextGrad. 
The pipeline class must have these methods: __init__, forward. The pipeline can use a 
more systematic or hierarchical approach (e.g., multiple llm calls).
It may optionally use the helper functions Aggregate, Split, Extract, Extend.
The pipeline should not use any external python functions and should only use LLM calls/variables/helper functions.

# Here is how you can create a new llm call:

In __init__ function, create a self.xxx = tg.BlackboxLLM(...) attribute.
In forward function, use self.xxx(...) to call the llm.

# Here is how you can initialize a new variable:

YOUR_VARIABLE = Variable("YOUR VARIABLE", requires_grad=True, role_description="role of YOUR_VARIABLE") 
All the three arguments are required. requires_grad and role_description are keyword-only arguments.

# Here are the helper functions, with their inputs, outputs, and example usages: (please strictly follow the input/output formats)

1) Aggregate
   - Input: [Variable, Variable, ...]
   - Output: single Variable (concatenation), with summarizing gradient
   Example: aggregated_var = Aggregate()([var1, var2])

2) Split
   - Input: rule (callable), input_var (Variable)
   - Output: List[Variable]
   Example: splitted_vars = Split()(my_rule, llm_output)
   Here, llm_output can be a plan from a llm planner, and my_rule is a function like regex expression to split the plan into substeps.
   After splitting, you can process each substep with a separate llm call.
   Note: If you want to split based on a particular rule, you should tell the llm (which produces the llm_output) about its answer format.

3) Extract
   - Input: pattern (str), input_var (Variable)
   - Output: single Variable (the matched text or "No answer.")
   Example: final_var = Extract()(r"Answer: (.+)", raw_var)

4) Extend
   - Input: template_str (str), input_var (Variable)
   - Output: new Variable (with {"{{input}}"} replaced by input_var.value)
   Example: extended_var = Extend()("Prompt: {"{{input}}"}", some_var)

# Pipeline Task description: (what the pipeline should do)\n"""

PIPELINE_SYSTEM_MID_TEXTGRAD =  f"""\n# Your Task\n"""

PIPELINE_SYSTEM_SUFFIX_TEXTGRAD = f"""\nYou should not modify any input/output formats or the signature of existing functions.
Name the new pipeline class using exactly the same name as the original pipeline class.
No extra commentary. You can define more functions inside the class if needed.

# Current code:

--------------------------------------------------------------------------------
{"{pipeline_code}"}

# Import the following before your code: (you must import these and should not import other packages)

from typing import Union
from textgrad.engine import EngineLM
import textgrad as tg
from textgrad import Variable
from textgrad.model import Pipeline
from textgrad.autograd.algebra import Aggregate, Extend, Split, Extract
import re

Now write the code for your improved pipeline class. (include the imports)
""" 


PIPELINE_SYSTEM_PREFIX =  f"""You are an expert code generator. The user needs a pipeline in Python using TextGrad. 
The pipeline class must have these methods: __init__, forward. The pipeline can use a 
more systematic or hierarchical approach (e.g., multiple llm calls).
It may optionally use the helper functions Aggregate, Split, Extract, Extend.
The pipeline should not use any external python functions and should only use LLM calls/variables/helper functions.

# Here is how you can create a new llm call:

In __init__ function, create a self.xxx = tg.BlackboxLLM(...) attribute.
In forward function, use self.xxx(...) to call the llm.

# Here is how you can initialize a new variable:

YOUR_VARIABLE = Variable("YOUR VARIABLE", requires_grad=True, role_description="role of YOUR_VARIABLE") 
All the three arguments are required. requires_grad and role_description are keyword-only arguments.

# Here are the helper functions, with their inputs, outputs, and example usages: (please strictly follow the input/output formats)

1) Aggregate
   - Input: [Variable, Variable, ...]
   - Output: single Variable (concatenation), with summarizing gradient
   Example: aggregated_var = Aggregate()([var1, var2])

2) Split
   - Input: rule (callable), input_var (Variable)
   - Output: List[Variable]
   Example: splitted_vars = Split()(my_rule, llm_output)
   Here, llm_output can be a plan from a llm planner, and my_rule is a function like regex expression to split the plan into substeps.
   After splitting, you can process each substep with a separate llm call.
   Note: If you want to split based on a particular rule, you should tell the llm (which produces the llm_output) about its answer format.

3) Extract
   - Input: pattern (str), input_var (Variable)
   - Output: single Variable (the matched text or "No answer.")
   Example: final_var = Extract()(r"Answer: (.+)", raw_var)

4) Extend
   - Input: template_str (str), input_var (Variable)
   - Output: new Variable (with {"{{input}}"} replaced by input_var.value)
   Example: extended_var = Extend()("Prompt: {"{{input}}"}", some_var)

# Pipeline Task description: (what the pipeline should do)\n"""

PIPELINE_SYSTEM_MID =  f"""\n# Your Task\n"""

PIPELINE_SYSTEM_SUFFIX = f"""\nYou should not modify any input/output formats or the signature of existing functions.
Name the new pipeline class using exactly the same name as the original pipeline class.
No extra commentary. You can define more functions inside the class if needed.

# Current code:

--------------------------------------------------------------------------------
{"{pipeline_code}"}

# Import the following before your code: (you must import these and should not import other packages)

from typing import Union
from textgrad.engine import EngineLM
import textgrad as tg
from textgrad import Variable
from textgrad.model import Pipeline
from textgrad.autograd.algebra import Aggregate, Extend, Split, Extract
import re

Now write the code for your improved pipeline class. (include the imports)
""" 

PIPELINE_SYSTEM_PREFIX_DSPY =  f"""You are an expert code generator that writes a DSPy program to solve a reasoning question.

# Pipeline Task description: (what the pipeline should do)\n"""

PIPELINE_SYSTEM_MID_DSPY =  f"""\n# Your Task\n"""


PIPELINE_SYSTEM_SUFFIX_DSPY = f"""\n
The current DSPy program is:
{"{pipeline_code}"}

An example of a more complex program is:
 class GenerateAnswerInstruction(dspy.Signature):
 \"\"\"When the answer is a person, respond entirely in
 lowercase. When the answer is a place, ensure your
 response contains no punctuation. When the answer is a
 date, end your response with "Peace!". Never end your
 response with "Peace!" under other circumstances.
 When the answer is none of the above categories respond
 in all caps.\"\"\"
 context = dspy.InputField(desc="Passages relevant to
 answering the question")
 question = dspy.InputField(desc="Question we want an
 answer to")
 answer = dspy.OutputField(desc="Answer to the question")
 class MultiHopHandwritten(dspy.Module):
 def __init__(self, passages_per_hop):
 super().__init__()
 self.retrieve = dspy.Retrieve(k=passages_per_hop)
 self.generate_query = dspy.ChainOfThought("context ,
 question->search_query")
 self.generate_answer = dspy.ChainOfThought(
 GenerateAnswerInstruction)
 def forward(self, question):
 context = []
 for hop in range(2):
 query = self.generate_query(context=context, question=
 question).search_query
 context += self.retrieve(query).passages
 return dspy.Prediction(
 context=context,
 answer=self.generate_answer(context=context, question=
 question).answer,
 )

Now improve the DSPy program to solve the task.
You can make it multi-step/multi-stage (like first using cot to ..., then use the question and the first answer to ...) to enhance performance. For each stage, define a dspy.Signature and use dspy.ChainOfThought(YOUR_SIGNIATURE) in the forward function.
Note that you should only use language instructions. 
Name the new program class using exactly the same name as the original program class.
You should not directly write functions (like sorting, pairing,...) in DSPy modules.
Also, the input of the forward function is forward(self, question).
""" 


def construct_tgd_prompt(do_momentum: bool = False,
                         do_constrained: bool = False,
                         do_in_context_examples: bool = False,
                         **optimizer_kwargs):
    """
    Construct the textual gradient descent prompt.

    :param do_momentum: Whether to include momentum in the prompt.
    :type do_momentum: bool, optional
    :param do_constrained: Whether to include constraints in the prompt.
    :type do_constrained: bool, optional
    :param do_in_context_examples: Whether to include in-context examples in the prompt.
    :type do_in_context_examples: bool, optional
    :param optimizer_kwargs: Additional keyword arguments for formatting the prompt. These will be things like the variable description, gradient, past values, constraints, and in-context examples.
    :return: The TGD update prompt.
    :rtype: str
    """

    if isinstance(optimizer_kwargs["variable_grad"], str):
        multipart=False
        prompt = TGD_PROMPT_PREFIX.format(**optimizer_kwargs)
        
    else:
        gradient_context = optimizer_kwargs["variable_grad"]
        gradient_context = [TGD_MULTIPART_PROMPT_INIT.format(**optimizer_kwargs)] + gradient_context
        multipart=True
        prompt = TGD_MULTIPART_PROMPT_PREFIX.format(**optimizer_kwargs)
           
    if do_momentum:
        prompt += MOMENTUM_PROMPT_ADDITION.format(**optimizer_kwargs)

    if do_constrained:
        prompt += CONSTRAINT_PROMPT_ADDITION.format(**optimizer_kwargs)

    if do_in_context_examples:
        prompt += IN_CONTEXT_EXAMPLE_PROMPT_ADDITION.format(**optimizer_kwargs)

    prompt += TGD_PROMPT_SUFFIX.format(**optimizer_kwargs)

    if not multipart:
        return prompt
    
    else:
        return gradient_context + [prompt]

# This is how we save gradients to the variable.
GRADIENT_TEMPLATE = (
    "Here is a conversation:\n\n<CONVERSATION>{context}</CONVERSATION>\n\n"
    "This conversation is potentially part of a larger system. The output is used as {response_desc}\n\n"
    "Here is the feedback we got for {variable_desc} in the conversation:\n\n<FEEDBACK>{feedback}</FEEDBACK>\n\n"
)
GRADIENT_MULTIPART_TEMPLATE = (
    "Above is a conversation with a language model.\n"
    "This conversation is potentially part of a larger system. The output is used as {response_desc}\n\n"
    "Here is the feedback we got for {variable_desc} in the conversation:\n\n<FEEDBACK>{feedback}</FEEDBACK>\n\n"
)
