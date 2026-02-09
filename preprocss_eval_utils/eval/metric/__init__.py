from .ner_metric import NERMetric
from .re_metric import REMetric
from convert.utils.constant import NER, RE


def get_metric(task):
    if task == NER:
        return NERMetric
    elif task == RE:
        return REMetric
    else:
        raise ValueError("Invalid task: %s" % task)
