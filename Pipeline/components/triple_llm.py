import json
import os
import re
from tqdm import tqdm
from openai import AzureOpenAI


class GeneratorGPT:

    def __init__(self):
        dir_path = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(dir_path, "openai_config.json")
        config = json.load(open(config_path, "r", encoding="utf-8"))
        self.region = config["REGION"]
        self.model = config["MODEL"]
        self.api_key = config["API_KEY"]
        self.api_base = config["API_BASE"]
        self.endpoint = f"{self.api_base}/{self.region}"
        self.client = AzureOpenAI(
            api_key=self.api_key,
            api_version="2024-08-01-preview",
            azure_endpoint=self.endpoint,
        )

    def generate_response(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=8000,
            temperature=0.3,
        )
        message = response.choices[0].message.content
        return message


def get_items(directory_path):
    # acquire all the files and folders in the directory
    all_items = os.listdir(directory_path)
    folder_names = [
        item for item in all_items if os.path.isdir(os.path.join(directory_path, item))
    ]
    return folder_names


def llm_triple(document, entities, labelSet):
    generator = GeneratorGPT()
    instruction = "I have a document and a list of entities extracted from it. I need you to help me identify and describe the relationships between these entities based on the context in the document and relation label set provided."
    guidelines = "Read the document and the list of entities provided. 1.Identify relationships between the entities based on the context provided in the document. 2.Please use the relationship in the labelSet. 3.You must response a complete list of triples."
    format = 'Provide the types in the following json format: [{"head": "entity1", "relation": "relationship", "tail": "entity2"},...].'
    instruction_dict = {
        "instruction": instruction,
        "guidelines": guidelines,
        "format": format,
        "document": document,
        "labelSet": labelSet,
        "entity_list": entities,
    }
    prompt = json.dumps(instruction_dict)
    response = generator.generate_response(prompt)
    return response


def post_process(llm_response):
    if not llm_response:
        return []
    without_newlines = re.sub(r"\n", "", llm_response)
    match = re.search(r"\[(.*?)\]", without_newlines)
    if match:
        list_str = match.group(1)
        res_list = "[" + list_str + "]"  # convert to a list
        try:
            clean_list = json.loads(res_list)
        except json.JSONDecodeError:
            print("json decode error")
            clean_list = []
    else:
        print("error in postprocess the response.")
        clean_list = []
    return clean_list


def get_entities(entities_dict):
    entities_list = []
    for one_dict in entities_dict:
        mentions = one_dict["mentions"]
        for mention in mentions:
            entities_list.append(mention)
    return entities_list


def main(domain_directory, labelSet):
    all_article_folders = get_items(domain_directory)
    for one_article_folder in tqdm(all_article_folders):
        files = os.listdir(f"{domain_directory}/{one_article_folder}")
        if "EntitiesResults_final_annotated.json" not in files:
            print(f"{one_article_folder} has no EntitiesResults_final_annotated.json")
            continue
        if "TriplesResults_llm.json" in files:
            print(f"{one_article_folder} has TriplesResults_llm.json")
            continue
        with open(
            os.path.join(
                domain_directory,
                one_article_folder,
                "EntitiesResults_final_annotated.json",
            ),
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)
            document = data["document"]
            title = data["title"]
            print(f"Processing {title}")
            entities_dict = data["entities"]
            entities = get_entities(entities_dict)
            raw_response = llm_triple(document, entities, labelSet)
            # print("raw_response:", raw_response)
            triples_llm = post_process(raw_response)
            filtered_triples = post_process_triple(triples_llm, entities, labelSet)
            new_data = {
                "domain": data["domain"],
                "title": title,
                "document": document,
                "triples_llm_raw": raw_response,
                "triples_llm": filtered_triples,
                "domain_labelSet": labelSet,
            }
            with open(
                os.path.join(
                    domain_directory, one_article_folder, "TriplesResults_llm.json"
                ),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(new_data, f, indent=4, ensure_ascii=False)


def construct_labelSet(domain_directory):
    """get dimain label set"""
    all_article_folders = get_items(domain_directory)
    label_set = []
    for one_article_folder in all_article_folders:
        files = os.listdir(f"{domain_directory}/{one_article_folder}")
        if "TriplesResults_wiki.json" not in files:
            print(f"{one_article_folder} has no TriplesResults_wiki.json")
            continue
        with open(
            os.path.join(
                domain_directory, one_article_folder, "TriplesResults_wiki.json"
            ),
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)
            triples = data["triples_wiki"]
            for triple in triples:
                label_set.append(triple["relation"])
    return list(set(label_set))


def post_process_triple(triples, entities, labelSet) -> list:
    """make sure the head and tail in triples are in entities, and the relation in labelSet"""
    new_triples = []
    for triple in triples:
        if (
            triple["head"] in entities
            and triple["tail"] in entities
            and triple["relation"] in labelSet
        ):
            new_triples.append(triple)
    return new_triples


if __name__ == "__main__":
    if len(os.sys.argv) != 2:
        print("Please provide the data directory path as an argument.")
        exit(1)
    data_dir = os.sys.argv[1]  # the path of raw articles
    # data_dir = ""
    # modify the domain
    domains = [
        "Communication",
        "Education",
        "Energy",
        "Entertainment",
        "Government",
        "Human_behavior",
        "Internet",
        "Politics",
        "Society",
    ]
    for domain in domains:
        domain_dir = f"{data_dir}/{domain}"
        domain_label_set = construct_labelSet(domain_dir)
        print(f"domain_label_set_len: {len(domain_label_set)}")
        main(domain_dir, domain_label_set)
