"""get the final entites using the MentionsResults_Type.json file and wikidata"""

import json
import time
import requests
import os
import re
from tqdm import tqdm

# from openai import AzureOpenAI


def get_items(directory_path):
    # acquire all the files and folders in the directory
    all_items = os.listdir(directory_path)
    folder_names = [
        item for item in all_items if os.path.isdir(os.path.join(directory_path, item))
    ]
    return folder_names


def fetch_entity_id(mention, language="en"):
    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "format": "json",
        "search": mention,
        "language": language,
        "type": "item",
        "limit": 1,
    }
    response = requests.get(url, params=params)
    data = response.json()
    if data["search"]:
        return data["search"][0]["id"]
    return None


def fetch_entity_type(entity_id, language="en"):
    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbgetentities",
        "format": "json",
        "ids": entity_id,
        "languages": language,
        "props": "claims",
    }
    response = requests.get(url, params=params)
    data = response.json()

    if entity_id in data["entities"]:
        entity = data["entities"][entity_id]
        if "claims" in entity and "P31" in entity["claims"]:
            instance_of = entity["claims"]["P31"][0]["mainsnak"]["datavalue"]["value"][
                "id"
            ]
            return instance_of
    return None


def get_entity_label(entity_id, language="en"):
    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbgetentities",
        "format": "json",
        "ids": entity_id,
        "languages": language,
        "props": "labels",
    }
    response = requests.get(url, params=params)
    data = response.json()

    if entity_id in data["entities"]:
        entity = data["entities"][entity_id]
        if "labels" in entity and language in entity["labels"]:
            return entity["labels"][language]["value"]
    return None


def group_mentions_by_id(mentions, language="en") -> dict:
    start_time = time.time()
    id_to_mentions = {}
    for mention in tqdm(mentions):
        entity_id = fetch_entity_id(mention, language)
        if entity_id:
            if entity_id not in id_to_mentions:
                id_to_mentions[entity_id] = []
            id_to_mentions[entity_id].append(mention)
    end_time = time.time()
    print(f"Grouping mentions by ID took {end_time - start_time:.2f} seconds.")
    return id_to_mentions


def giving_type(mentions_wikiId) -> dict:
    wiki_type = {}
    print("Giving type to mentions...")
    for wiki_id, mention_list in tqdm(mentions_wikiId.items()):
        entity_id = wiki_id
        entity_type_id = fetch_entity_type(entity_id)
        if entity_type_id:
            entity_type_label = get_entity_label(entity_type_id)
            for mention in mention_list:
                wiki_type[mention] = entity_type_label
    return wiki_type


def final_type():
    pass


def change_format(mention_list) -> dict:
    mentions_type_dict = {}
    for mention in mention_list:
        mentions_type_dict[mention[0]] = mention[1]
    return mentions_type_dict


def get_entities(mention_dict, grouped_mentions):
    seen_entities = set()
    final_entities = []
    for entity_id, mention_list in grouped_mentions.items():
        type = mention_dict[mention_list[0]]
        one_entity = {
            "mentions": mention_list,
            "type": type,
        }
        final_entities.append(one_entity)
        for mention in mention_list:
            seen_entities.add(mention)
    for mention, type in mention_dict.items():
        if mention not in seen_entities:
            one_entity = {
                "mentions": [mention],
                "type": type,
            }
            final_entities.append(one_entity)
    return final_entities


def get_all_types(
    mentions_list,
    wiki_type,
    spacy_mentions,
    triple_mentions,
    type_mentions,
    llm_mentions_sent,
) -> dict:
    all_types = {}
    type_mapping = {
        "PERSON": "person",
        "ORG": "organization",
        "GPE": "geo-political entity",
        "FAC": "facility",
        "PRODUCT": "product",
        "EVENT": "event",
        "WORK_OF_ART": "work of art",
        "LAW": "law",
        "LANGUAGE": "language",
        "DATE": "date",
        "TIME": "time",
        "PERCENT": "percent",
        "MONEY": "money",
        "QUANTITY": "quantity",
        "NORP": "nationality or religious or political group",
        "CARDINAL": "cardinal number",
        "ORDINAL": "ordinal number",
        "LOC": "location",
    }
    for mention_content, mention_type in spacy_mentions.items():
        if mention_content not in all_types and mention_content in mentions_list:
            if mention_type in type_mapping:
                all_types[mention_content] = type_mapping[mention_type].lower()
            else:
                all_types[mention_content] = mention_type.lower()
    for mention_content, mention_type in type_mentions.items():
        if mention_content not in all_types and mention_content in mentions_list:
            if mention_type in type_mapping:
                all_types[mention_content] = type_mapping[mention_type].lower()
            else:
                all_types[mention_content] = mention_type.lower()
    for mention_content, mention_type in llm_mentions_sent.items():
        if mention_content not in all_types and mention_content in mentions_list:
            if (
                mention_type.lower() in type_mapping.keys()
                or mention_type.lower() in type_mapping.values()
            ):
                all_types[mention_content] = mention_type.lower()
    for mention_content, mention_type in wiki_type.items():
        if mention_content not in all_types and mention_content in mentions_list:
            if mention_type in type_mapping:
                all_types[mention_content] = type_mapping[mention_type].lower()
            else:
                if mention_type:
                    all_types[mention_content] = mention_type.lower()
    for mention_content, mention_type in triple_mentions.items():
        if mention_content not in all_types and mention_content in mentions_list:
            if mention_type in type_mapping:
                all_types[mention_content] = type_mapping[mention_type].lower()
            else:
                all_types[mention_content] = "misc"
    if len(all_types) != len(mentions_list):
        for mention in mentions_list:
            if mention not in all_types:
                all_types[mention] = "misc"
    return all_types


def main(domain_directory, all_article_folders):
    for one_article_folder in all_article_folders:
        # if one_article_folder != "Global_Entrepreneurship_Week":
        #     continue
        files = os.listdir(f"{domain_directory}/{one_article_folder}")
        if (
            "MentionsResults.json" not in files
            or "MentionsResults_Refined.json" not in files
        ):
            continue
        if "EntitiesResults.json" in files:
            print(f"{one_article_folder} has EntitiesResults.json")
            continue
        ######### all mentions with type #########
        with open(
            os.path.join(domain_directory, one_article_folder, "MentionsResults.json"),
            "r",
            encoding="utf-8",
        ) as res_file:
            res_data = json.load(res_file)
            spacy_mentions = change_format(res_data["spacy_mentions"])
            triple_mentions = change_format(res_data["triple_mentions"])
            type_mentions = change_format(res_data["type_mentions"])
            llm_mentions_sent = change_format(res_data["llm_mentions_sent"])

        ######### deal with refined mentions #########
        with open(
            os.path.join(
                domain_directory, one_article_folder, "MentionsResults_Refined.json"
            ),
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)
            document = data["document"]
            mentions = data["refined_mentions"]

            ####### the mentions cluster/wikidata#######
            grouped_mentions = group_mentions_by_id(mentions)
            # print(f"grouped_mentions: {grouped_mentions}")
            # for entity_id, mention_list in grouped_mentions.items():
            #     print(f"Entity ID: {entity_id}")
            #     print(f"Mentions: {mention_list}")
            # mention_dict = change_format(mentions)
            # final_entities = get_entities(mention_dict, grouped_mentions)

            ######### giving type to the mentions #########
            wiki_type = giving_type(grouped_mentions)
            all_types = get_all_types(
                mentions,
                wiki_type,
                spacy_mentions,
                triple_mentions,
                type_mentions,
                llm_mentions_sent,
            )
            final_entities = get_entities(all_types, grouped_mentions)
            print(f"the number of final entities: {len(final_entities)}")
            new_data = {
                "domain": data["domain"],
                "title": data["title"],
                "document": document,
                "grouped_entities": grouped_mentions,
                "entities": final_entities,
            }
            with open(
                os.path.join(
                    domain_directory, one_article_folder, "EntitiesResults.json"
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
    domain = "Food_and_drink"  # modify the domain
    domain_dir = f"{data_dir}/wikiData/{domain}"
    all_article_folders = get_items(domain_dir)
    main(domain_dir, all_article_folders)
