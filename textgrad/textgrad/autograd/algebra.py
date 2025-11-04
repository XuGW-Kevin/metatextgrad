## Operations over variables.
from typing import List, Set
from textgrad import logger
from textgrad.variable import Variable
from textgrad.engine import EngineLM
from .reduce_prompts import construct_reduce_prompt, REDUCE_MEAN_SYSTEM_PROMPT
from .function import Function, BackwardContext
import re

def _reduce_gradients_mean(gradients: Set[Variable], backward_engine: EngineLM) -> Variable:
    """A function to reduce gradients by taking the "mean" of the gradients. 
    In this case, we use a summarization model to summarize the gradients.
    This can be helpful in batch training, where we want to average the gradients over a batch.

    :param gradients: Gradients to summarize together
    :type gradients: Set[Variable]
    :param backward_engine: The engine to summarize gradients. 
    :type backward_engine: EngineLM
    :return: The reduce(summarized) gradients
    :rtype: Variable
    """
    gradient_reduce_prompt = construct_reduce_prompt(gradients)
    reduced_gradients = backward_engine(gradient_reduce_prompt, system_prompt=REDUCE_MEAN_SYSTEM_PROMPT)
    gradient_descriptions = set([g.get_role_description() for g in gradients])
    gradient_descriptions = ", ".join(gradient_descriptions)
    reduced_gradients_variable = Variable(reduced_gradients, role_description=gradient_descriptions)
    logger.info(f"Reduced gradients", extra={"reduced_gradients": reduced_gradients_variable.value})
    # TODO: We need to add context for these gradients
    # Otherwise, .get_gradient_and_context_text() will return an empty string
    logger.info(f"Reduced gradients", extra={"reduced_gradients": reduced_gradients_variable.value})
    return reduced_gradients_variable


class Sum(Function):
    """
    Represents a sum operation on a list of variables. 
    In TextGrad, sum is simply concatenation of the values of the variables.

    :param variables: The list of variables to be summed (concatenated).
    :type variables: List[Variable]
    :return: A new variable representing the sum of the input variables.
    :rtype: Variable
    """

    def forward(self, variables: List[Variable]) -> Variable:
        """
        Performs the forward pass of the sum (concatenation) operation.

        :param variables: The list of variables to be summed.
        :type variables: List[Variable]
        :return: A new variable representing the sum of the input variables.
        :rtype: Variable
        """
        concat_values = "\n".join([v.get_value() for v in variables])
        role_descriptions = set([v.get_role_description() for v in variables])
        role_descriptions = ", ".join(role_descriptions)
        
        total = Variable(
            value=concat_values,
            predecessors=variables,
            role_description=f"a combination of the following: {role_descriptions}",
            requires_grad=any([v.requires_grad for v in variables]),
        )
        
        total.set_grad_fn(BackwardContext(backward_fn=self.backward,
                                          summation=total))
        
        return total

        
    def backward(self, summation: Variable, backward_engine: EngineLM):
        """
        Performs the backward pass of the sum operation.
        This is simply an idempotent operation, where we pass the feedback to the predecessors variables.

        :param summation: The variable representing the sum.
        :type summation: Variable
        :param backward_engine: The backward engine used for backpropagation.
        :type backward_engine: EngineLM
        """
        children_variables = summation.predecessors
        summation_gradients = summation.get_gradient_text()
        for variable in children_variables: 
            if summation_gradients == "":
                variable_gradient_value = ""
            else:
                variable_gradient_value = f"Here is the combined feedback we got for this specific {variable.get_role_description()} and other variables: {summation_gradients}."
                
            logger.info(f"Idempotent backward", extra={"v_gradient_value": variable_gradient_value, 
                                                    "summation_role": summation.get_role_description()})

            var_gradients = Variable(value=variable_gradient_value, 
                                    role_description=f"feedback to {variable.get_role_description()}")
            variable.gradients.add(var_gradients)
            
            if summation._reduce_meta != []:
                var_gradients._reduce_meta.extend(summation._reduce_meta)
                variable._reduce_meta.extend(summation._reduce_meta)

            variable.gradients.add(Variable(value=variable_gradient_value, 
                                            role_description=f"feedback to {variable.get_role_description()}"))


class Aggregate(Function):
    """This function is WIP
    """
    def forward(self, variables: List[Variable]) -> Variable:
        """
        Aggregates a list of variables.
        In TextGrad, forward pass of aggregation is simply concatenation of the values of the variables.
        The backward pass performs a reduction operation on the gradients of the variables.
        This reduction is currently an LLM call to summarize the gradients.

        :param variables: The list of variables to be aggregated.
        :type variables: List[Variable]
        :return: The aggregated variable.
        :rtype: Variable
        """
        concat_values = "\n".join([v.get_value() for v in variables])
        role_descriptions = set([v.get_role_description() for v in variables])
        role_descriptions = ", ".join(role_descriptions)
        
        # We create a unique meta tag that identifies which variables are aggregated together.
        # We also need to communicate to the variables that they are part of a mean operation.
        reduce_meta = {"op": _reduce_gradients_mean, "id": id(variables)}
        
        aggregated_variable = Variable(value=concat_values, 
                                    role_description=f"a combination of the following variables: {role_descriptions}.",
                                    predecessors=variables,
                                    requires_grad=any([v.requires_grad for v in variables]))
        
        aggregated_variable.set_grad_fn(BackwardContext(backward_fn=self.backward,
                                                        aggregated_variable=aggregated_variable))
        
        aggregated_variable._reduce_meta = [reduce_meta]
        return aggregated_variable
        
    def backward(self, aggregated_variable: Variable, backward_engine: EngineLM):
        children_variable = aggregated_variable.predecessors
        for variable in children_variable:
            aggregate_gradients = aggregated_variable.get_gradient_text()
        if aggregate_gradients == "":
            variable_gradient_value = ""
        else:
            variable_gradient_value = f"Here is the combined feedback we got for this specific {variable.get_role_description()} and other variables: {aggregate_gradients}."
            
        logger.info(f"aggregation backward", extra={"v_gradient_value": variable_gradient_value, 
                                                "aggregation_role": aggregated_variable.get_role_description()})

        var_gradients = Variable(value=variable_gradient_value, 
                                role_description=f"feedback to {variable.get_role_description()}")
        variable.gradients.add(var_gradients)
        
        if aggregated_variable._reduce_meta != []:
            var_gradients._reduce_meta.extend(aggregated_variable._reduce_meta)
            variable._reduce_meta.extend(aggregated_variable._reduce_meta)


class Split(Function):
    """
    Represents a split operation that divides the input Variable into multiple Variables
    based on given rules. During the backward pass,
    it aggregates gradients from the split Variables and propagates them back to the
    original input Variable.
    """

    def forward(self, rule, input_var: Variable) -> List[Variable]:
        """
        Performs the forward pass of the split operation.
        """
        raw_response = input_var.get_value()
        responses = rule(raw_response)
        
        split_vars = []
        for idx, instr in enumerate(responses):
            var = Variable(
                value=instr,
                predecessors=[input_var],
                role_description=f"reponse for part {idx+1}",
                requires_grad=input_var.requires_grad,
            )
            var.set_grad_fn(BackwardContext(
                backward_fn=self.backward,
                split_var=var
            ))
            split_vars.append(var)
        
        return split_vars

    def backward(self, split_var: Variable, backward_engine: EngineLM):
        """
        Performs the backward pass of the split operation.

        Aggregates gradients from all split Variables and propagates them back to
        the original input Variable.

        :param split_var: The split Variable receiving gradients.
        :type split_var: Variable
        :param backward_engine: The backward engine used for backpropagation.
        :type backward_engine: EngineLM
        """
        input_var = list(split_var.predecessors)[0]
        grad_text = split_var.get_gradient_text()
        
        if grad_text:
            feedback = f"feedback from split instructions:\n{grad_text}"
        else:
            feedback = "No feedback received from split instructions."
        
        logger.info("Aggregating gradients from split Variables.", extra={
            "feedback": feedback
        })
        
        # Create a gradient Variable to add to the input_var's gradients
        grad_var = Variable(
            value=feedback,
            role_description="aggregated_feedback_from_split",
        )
        
        input_var.gradients.add(grad_var)
        
        # If there are any reduction meta-data, propagate them as well
        if hasattr(split_var, '_reduce_meta') and split_var._reduce_meta:
            grad_var._reduce_meta.extend(split_var._reduce_meta)
            input_var._reduce_meta.extend(split_var._reduce_meta)

class Extract(Function):
    """
    Represents an extract operation that retrieves the content following the
    given label from the input Variable. During the backward pass,
    it propagates the gradients directly back to the original input Variable.
    """

    def forward(self, pattern: str, input_var: Variable) -> Variable:
        """
        Performs the forward pass of the extract operation.
        Extracts the content following the given label from the input Variable's value.
        """
        executer_response = input_var.get_value()
        match = re.search(pattern, executer_response, re.DOTALL)
        execution_answer = match.group(1).strip() if match else "No answer."
        
        extracted_var = Variable(
            value=execution_answer,
            predecessors=[input_var],
            role_description="extracted answer",
            requires_grad=input_var.requires_grad,
        )
        
        extracted_var.set_grad_fn(BackwardContext(
            backward_fn=self.backward,
            extracted_var=extracted_var
        ))
        
        return extracted_var

    def backward(self, extracted_var: Variable, backward_engine: EngineLM):
        """
        Performs the backward pass of the extract operation.
        
        Propagates the gradient from the extracted Variable back to the original input Variable.
    
        :param extracted_var: The Variable receiving gradients.
        :type extracted_var: Variable
        :param backward_engine: The backward engine used for backpropagation.
        :type backward_engine: EngineLM
        """
        input_var = list(extracted_var.predecessors)[0]
        grad_text = extracted_var.get_gradient_text()
        
        if grad_text:
            feedback = f"{grad_text}"
        else:
            feedback = "No feedback received."
        
        logger.info("Propagating gradients back to executer_response.", extra={
            "feedback": feedback
        })
        
        # Create a gradient Variable to add to the input_var's gradients
        grad_var = Variable(
            value=feedback,
            role_description="feedback_from_extracted_answer",
        )
        
        input_var.gradients.add(grad_var)
        
        # If there are any reduction meta-data, propagate them as well
        if hasattr(extracted_var, '_reduce_meta') and extracted_var._reduce_meta:
            grad_var._reduce_meta.extend(extracted_var._reduce_meta)
            input_var._reduce_meta.extend(extracted_var._reduce_meta)
            
class Extend(Function):
    """
    Represents an extend operation that inserts the value of an input Variable
    into a template string containing a placeholder (`{{input}}`). During the
    backward pass, it propagates the gradients from the new Variable back to
    the original input Variable.
    
    :param variables: The list of Variables to be processed.
    :type variables: List[Variable]
    :return: A single Variable representing the extended string.
    :rtype: Variable
    """

    def forward(self, template_str: str, input_var: Variable) -> Variable:
        """
        Performs the forward pass of the extend operation.
        
        Replaces the `{input}` placeholder in the template string with the value
        of the input Variable.
    
        :param template_str: The template string containing `{input}` placeholder.
        :type template_str: str
        :param input_var: The Variable whose value will replace the placeholder.
        :type input_var: Variable
        :return: A new Variable containing the extended string.
        :rtype: Variable
        """
        if "{input}" not in template_str:
            raise ValueError("Template string must contain '{input}' placeholder.")
        
        # Replace the placeholder with the input Variable's value
        extended_str = template_str.replace("{input}", input_var.get_value())
        
        extended_var = Variable(
            value=extended_str,
            predecessors=[input_var],
            role_description="extended_string",
            requires_grad=input_var.requires_grad,
        )
        
        extended_var.set_grad_fn(BackwardContext(
            backward_fn=self.backward,
            extended_var=extended_var
        ))
        
        logger.info("Extended string with input Variable's value.", extra={
            "extended_value": extended_str
        })
        
        return extended_var

    def backward(self, extended_var: Variable, backward_engine: EngineLM):
        """
        Performs the backward pass of the extend operation.
        
        Propagates the gradient from the extended Variable back to the original
        input Variable.
    
        :param extended_var: The Variable receiving gradients.
        :type extended_var: Variable
        :param backward_engine: The backward engine used for backpropagation.
        :type backward_engine: EngineLM
        """
        input_var = list(extended_var.predecessors)[0]
        grad_text = extended_var.get_gradient_text()
        
        if grad_text:
            feedback = f"{grad_text}"
        else:
            feedback = "No feedback received."
        
        logger.info("Propagating gradients back to input Variable.", extra={
            "feedback": feedback
        })
        
        # Create a gradient Variable to add to the input_var's gradients
        grad_var = Variable(
            value=feedback,
            role_description="feedback_from_extended_string",
        )
        
        input_var.gradients.add(grad_var)
        
        # If there are any reduction meta-data, propagate them as well
        if hasattr(extended_var, '_reduce_meta') and extended_var._reduce_meta:
            grad_var._reduce_meta.extend(extended_var._reduce_meta)
            input_var._reduce_meta.extend(extended_var._reduce_meta)