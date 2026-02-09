from .re_extracter import REExtracter
from .ner_extracter import NERExtracter
from convert.utils.constant import NER, RE


def get_extracter(task):
    if task == NER:
        return NERExtracter
    elif task == RE:
        return REExtracter
