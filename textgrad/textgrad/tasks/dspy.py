from textgrad.tasks import load_task
from textgrad import Variable

try:
    import dspy
except ImportError:
    raise ImportError("Please install dspy to use DSPyDataset")

class DSPyDataset:
    def __init__(self, dataset_name : str = "BBH_word_sorting", evaluation_api : str = "gpt-4o"):
        self.train_set, self.val_set, self.test_set, self.eval_fn = load_task(dataset_name, evaluation_api=evaluation_api)
        self.task_description = self.train_set.get_task_description_dspy()
        self.train = [dspy.Example(question=x, answer=y).with_inputs("question") for x,y in self.train_set]
        self.dev = [dspy.Example(question=x, answer=y).with_inputs("question") for x,y in self.val_set]
        self.test = [dspy.Example(question=x, answer=y).with_inputs("question") for x,y in self.test_set]
            
    def metric(self, gold, pred, trace=None):
        y = Variable(gold.answer, requires_grad=False, role_description="correct answer for the query")
        response = Variable(pred.answer, requires_grad=False, role_description="response from the language model")
        try:
            eval_output_variable = self.eval_fn(inputs=dict(prediction=response, ground_truth_answer=y))
            return int(eval_output_variable.value)
        except:
            x = Variable("Question Type:" + self.train_set.get_question_type(), requires_grad=False, role_description="query to the language model")
            eval_output_variable = self.eval_fn([x, y, response])
            eval_output_parsed = self.eval_fn.parse_output(eval_output_variable)
            return int(eval_output_parsed)