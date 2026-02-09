import re
import json
from eval.extracter.extracter import Extracter

def extract_dict(text):
    pattern = r'```json\n(.*?)\n```'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        json_content = match.group(1)
        # 解析 JSON 内容
        data = json.loads(json_content)
    else:
        print("No JSON content found.")
        data = text
    return data


class NERExtracter(Extracter):
    def __init__(self, language="zh", NAN="NAN", prefix = "输入中包含的实体是：\n", Reject="No entity found."):
        super().__init__(language, NAN, prefix, Reject)

    def post_process(self, result):  
        try:      
            if type(result) == dict:
                rst = result  
            else:
                try:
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
        for key, values in rst.items(): # 'Group', ['Republican', 'Democratic']
            if type(key) != str or type(values) != list:
                print("type(key) != str or type(values) != list", result)
                continue
            for iit in values:
                if type(iit) == str:
                    new_record.append((iit, key))  # [('Republican', 'Group'), ('Democratic', 'Group')]
                elif type(iit) == list:
                    for mention in iit:
                        new_record.append((mention, key))
                # elif type(iit) == dict:
                #     for the_key, the_value in iit.items():
                #         if the_value and isinstance(the_value, list):
                #             for one in the_value:
                #                 new_record.append((one, the_key))
                else:
                    print("type(iit) != str", result)
                    continue
        print("####results:", new_record)
        return True, new_record


    def post_process_new_ner(self, result):
        try:
            rst = json.loads(result)
        except json.decoder.JSONDecodeError:
            print("json decode error", result)
            return False, []
        if type(rst) != dict:
            print("type(rst) != dict", result)
            return False, []
        new_record = []
        for key, values in rst.items(): # 'Group', ['Republican', 'Democratic']
            if type(key) != str or type(values) != list:
                print("type(key) != str or type(values) != list", result)
                continue
            for iit in values:
                if type(iit) == list:
                    new_record.append((iit, key))
                elif len(values) ==0 or type(iit) == str:
                    new_record.append((values, key))
                    break
                else:
                    print("type(iit) != str", result)
                    continue
        print("####results:", new_record)
        return True, new_record

