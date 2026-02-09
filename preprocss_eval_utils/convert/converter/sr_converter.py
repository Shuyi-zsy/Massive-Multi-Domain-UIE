import json
from collections import defaultdict
from .converter import Converter


class SRConverter(Converter):
    def __init__(self, language="zh", NAN="NAN", prefix=""):
        super().__init__(language, NAN, prefix)

    

    def get_label_dict(self, records):
        labels = defaultdict(list)
        for rel in records:
            head = rel['head']
            relation = rel['relation']
            tail = rel['tail']
            labels[relation].append({'head':head, 'tail':tail})
        return labels


    def convert_target(self, text, schema, label_dict):
        outputs=[]
        for it in schema:
            if it in label_dict:
                outputs.append(it)
        output_text = json.dumps(outputs, ensure_ascii=False)

        return self.prefix + output_text
    
