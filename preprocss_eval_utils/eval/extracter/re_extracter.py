import re
import json
from eval.extracter.extracter import Extracter

def extract_dict(text):
    pattern = r'```json\n(.*?)\n```'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        json_content = match.group(1)
        data = json.loads(json_content)
    else:
        data = {}
        print("No JSON content found.")
    return data


class REExtracter(Extracter):
    def __init__(self, language="zh", NAN="NAN", prefix="", Reject="No relation triples found."):
        super().__init__(language, NAN, prefix, Reject)


    def post_process(self, result):
        try:
            if type(result) == dict:
                rst = result  
            else:
                try:
                    # import pdb;
                    # pdb.set_trace()
                    rst = json.loads(result)
                except json.decoder.JSONDecodeError:
                    rst = extract_dict(result)
        except json.decoder.JSONDecodeError:
            print("json decode error", result)
            return False, []
        if type(rst) != dict:
            print("type(rst) != dict", result)
            return False, []
        new_record = []
        for key, values in rst.items():
            if type(key) != str or type(values) != list:
                print("type(key) != str or type(values) != list", result)
                continue
            for iit in values:
                if type(iit) != dict:
                    print("type(iit) != dict", result)
                    continue
                if 'head' in iit.keys():
                    head = iit.get('head', '')
                    tail = iit.get('tail', '')
                else:
                    head = iit.get('subject', '')
                    tail = iit.get('object', '')
                if type(head) != str or type(tail) != str:
                    print("type(head) != str or type(tail) != str", result)
                    continue
                new_record.append((head, key, tail))
        return True, new_record


   
