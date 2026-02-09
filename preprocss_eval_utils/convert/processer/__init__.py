from .ner_processer import NERProcesser
from .re_processer import REProcesser
from .sr_processer import SRProcesser

from convert.utils.constant import NER, RE, SR


def get_processer(task):
    if task == NER:
        return NERProcesser
    elif task == RE:
        return REProcesser
    elif task == SR:
        return SRProcesser
    else:
        raise KeyError
