from .ner_converter import NERConverter
from .re_converter import REConverter
from .sr_converter import SRConverter
from ..utils.constant import NER, RE, SR


def get_converter(task):
    if task == NER:
        return NERConverter
    elif task == RE:
        return REConverter
    elif task == SR:
        return SRConverter
    else:
        raise KeyError
