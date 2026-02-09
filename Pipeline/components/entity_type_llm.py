"""based on the result of MentionsResults_Refined.json, Entity Typing with LLM"""

import os
import re
import json
from openai import AzureOpenAI
import spacy
from tqdm import tqdm

entity_type_list = [
    "PERSON",
    "NORP",
    "FAC",
    "ORG",
    "GPE",
    "LOC",
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "LAW",
    "LANGUAGE",
    "DATE",
    "TIME",
    "Percent",
    "MONEY",
    "MISC",
]
entity_type_list_explain = [
    "Person",
    "Nationalities or religious or political groups",
    "Buildings, airports, highways, bridges, etc.",
    "Companies, agencies, institutions, etc.",
    "Countries, cities, states",
    "Non-GPE locations, mountain ranges, bodies of water",
    "Objects, vehicles, foods, etc. (Not services)",
    "Named hurricanes, battles, wars, sports events, etc.",
    "Titles of books, songs, etc.",
    "Named documents made into laws",
    "Any named language",
    "Absolute or relative dates or periods",
    "Times smaller than a day",
    "Percentage",
    "Monetary values, including unit",
    "Miscellaneous entities that do not fit into the other types",
]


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
            max_tokens=4096,
            temperature=0.5,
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


def post_process_type(raw_string):
    clean_dict = {}
    without_newlines = re.sub(r"\n", "", raw_string)
    match = re.search(r"\{(.*?)\}", without_newlines)
    if match:
        dict_str = match.group(1)
        res_dict = "{" + dict_str + "}"  # convert to a dict
        try:
            clean_dict = json.loads(res_dict)
        except json.JSONDecodeError:
            print("json decode error")
            clean_dict = {}
    else:
        print("error in postprocess the response.")
        clean_dict = {}
    return clean_dict


def llm_for_type(entity_info, types):
    types.append("misc")
    generator = GeneratorGPT()
    instruction = "I have a list of entities extracted from a text, and I need to assign a type in types to each entity. Please help me identify the type of each entity based on the context and types provided."
    guidelines = "Read the list of entities provided. 1.Identify the type of each entity based on the context provided. 2.Assign a type to each entity based on the context. 3.Provide the types in the following format: {Entity 1: Type 1, Entity 2: Type 2, ...}."
    instruction_dict = {
        "instruction": instruction,
        "guidelines": guidelines,
        "entities with context": entity_info,
        "types": types,
    }
    prompt = json.dumps(instruction_dict)
    response = generator.generate_response(prompt)
    return response


def merge_mentions(mentions, mentions_dict):
    for one in mentions:
        if one["type"] == "misc" and one["mentions"][0] in mentions_dict:
            one["type"] = mentions_dict[one["mentions"][0]]


def get_types(entities):
    candidate_mentions = []
    all_types = [
        "person",
        "organization",
        "geo-political entity",
        "facility",
        "product",
        "event",
        "work of art",
        "law",
        "language",
        "date",
        "time",
        "percent",
        "money",
        "quantity",
        "nationality or religious or political group",
        "cardinal number",
        "ordinal number",
        "location",
    ]
    for entity_info in entities:
        if entity_info["type"] == "misc":
            for one in entity_info["mentions"]:
                candidate_mentions.append(one)
            continue
        if entity_info["type"] not in all_types:
            all_types.append(entity_info["type"])
    return all_types, candidate_mentions


def find_context(entities, document):
    entities_context = []
    nlp = spacy.load("en_core_web_lg")
    doc = nlp(document)
    for entity in entities:
        for sentence in doc.sents:
            if entity in sentence.text:
                entities_context.append({"entity": entity, "context": sentence.text})
                break
    return entities_context


def main(domain_directory, all_article_folders):
    print(f"get type of misc entities with llm, articles:")
    for one_article_folder in tqdm(all_article_folders):
        # if one_article_folder != "Global_Entrepreneurship_Week":
        #     continue
        files = os.listdir(f"{domain_directory}/{one_article_folder}")
        if "EntitiesResults.json" not in files:
            continue
        if "EntitiesResults_type.json" in files:
            continue
        with open(
            os.path.join(domain_directory, one_article_folder, "EntitiesResults.json"),
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)
            document = data["document"]
            title = data["title"]
            # print(f"Processing {title}")
            all_entities = data["entities"]
            all_types, entitiesWithoutType = get_types(all_entities)
            entities_context = find_context(entitiesWithoutType, document)
            response_raw = llm_for_type(entities_context, all_types)
            mentions_type = post_process_type(response_raw)
            merge_mentions(all_entities, mentions_type)
            new_data = {
                "domain": data["domain"],
                "title": title,
                "document": document,
                "raw_response": response_raw,
                "entities_with_type": mentions_type,
                "final_entities": all_entities,
            }
            with open(
                os.path.join(
                    domain_directory, one_article_folder, "EntitiesResults_type.json"
                ),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(new_data, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    if len(os.sys.argv) != 2:
        print("Please provide the data directory path as an argument.")
        exit(1)
    data_dir = os.sys.argv[1]  # the path of raw articles
    # data_dir = ""
    domain = "Business"  # modify the domain
    domain_dir = f"{data_dir}/wikiData/{domain}"
    all_article_folders = get_items(domain_dir)
    main(domain_dir, all_article_folders)
