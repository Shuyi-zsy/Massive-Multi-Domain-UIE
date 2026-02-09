import json

def ner_format(text, schema):
    # example_input = f"Extract entities belonging to the following types: {schema} from the text: {text}"
    example_output_dict = {}
    for one in schema:
        example_output_dict[one] = [
            ["entity mention1", "entity mention3", "entity mention4"],
            ["entity mention2"],
        ]
    example_output = json.dumps(example_output_dict, ensure_ascii=False)
    new_instruct = f"{text}\nOutput Format: {example_output}"
    return new_instruct


def re_format(text, schema):
    # example_input = f"Extract relation triples with the following types: {schema} from the text: {text}"
    example_output_dict = {}
    for one in schema:
        example_output_dict[one] = [{"subject": "entity1", "object": "entity2"}]
    example_output = json.dumps(example_output_dict, ensure_ascii=False)
    new_instruct = f"{text}\nOutput Format: {example_output}"
    return new_instruct


if __name__ == "__main__":
    input_file = "MMUIE/ReDocRED/NER/test_split8.json"  # ReDocRED
    output_file = "MMUIE/ReDocRED/NER/test_split8_format.json"
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            out_instruction = json.loads(data.get("instruction", ""))
            instruction = out_instruction.get("instruction", "")
            schema = out_instruction.get("schema", "")
            input = out_instruction.get("input", "")
            if "NER" in input_file:
                new_instruction = ner_format(instruction, schema)
            elif "RE" in input_file:
                new_instruction = re_format(instruction, schema)
            new_out_instruction = {
                "instruction": new_instruction,
                "input": input,
                "schema": schema
            }
            data["instruction"] = json.dumps(new_out_instruction, ensure_ascii=False)
            with open(output_file, 'a', encoding='utf-8') as fw:
                fw.write(json.dumps(data, ensure_ascii=False) + "\n")
            fw.close()
    f.close()
