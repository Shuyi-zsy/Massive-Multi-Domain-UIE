import requests
import json
import time
from itertools import combinations
from tqdm import tqdm
import logging
import os
import re

# log
logger = logging.getLogger("wikidata_RE")
logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.DEBUG)
formatter = logging.Formatter("%(asctime)s -%(name)s -%(levelname)s -%(message)s")
ch.setFormatter(formatter)
logger.addHandler(ch)


requests.adapters.DEFAULT_RETRIES = 100


def get_property_info(property_id):
    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbgetentities",
        "ids": property_id,
        "sites": "wikidata",
        "props": "labels|descriptions",
        "languages": "en",
        "format": "json",
    }
    try:
        response = requests.get(url, params=params)
        data = response.json()
    except:
        logger.warning("Relation Parsing Failed for the SSL Error!")
        return None

    if "entities" in data:
        entity = data["entities"].get(property_id, {})
        # return json.dumps(entity, indent=4)
        return entity
    else:
        return None


def relation_id_to_relation(relation_idx_list, subject_entity, object_entity):
    relation_triples = []
    for pid in relation_idx_list:
        property_info = get_property_info(pid)
        if property_info:
            relation_triples.append(
                {
                    "subject": subject_entity,
                    "relation": property_info["labels"]["en"]["value"],
                    "object": object_entity,
                }
            )
    return relation_triples


def getMentionID(mention_list):
    for mention in mention_list:
        mention_idx = get_entity_id(mention)
        if mention_idx:
            return mention_idx, mention
    return None, None


def get_entity_id(entity_name):
    search_url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "search": entity_name,
        "language": "en",
        "limit": 1,
        "format": "json",
    }
    try:
        response = requests.get(search_url, params=params)
    except:
        logger.info("SSL Error (Entity ID), return None")
        return None

    if response.status_code == 200:
        data = response.json()
        if "search" in data and len(data["search"]) > 0:
            entity_id = data["search"][0]["id"]
            return entity_id
        else:
            logger.info(f"No entity found for: {entity_name}")
            return None
    else:
        logger.info(f"Error searching for entity: {response.status_code}")
        return None


def getRelation(head_idx, tail_idx, head_entity, tail_entity):
    sparql_query = """
    SELECT ?relation ?relationLabel WHERE {
      wd:%s ?relation wd:%s.
      SERVICE wikibase:label { bd:serviceParam wikibase:language "[AUTO_LANGUAGE],en". }
    }
    """ % (
        head_idx,
        tail_idx,
    )

    # Wikidata SPARQL endpoint
    endpoint_url = "https://query.wikidata.org/sparql"

    headers = {
        "User-Agent": "Mozilla/5.0 (Zhenbin Chen; zhenbinchan@gmail.com)",
        "Connection": "close",
    }

    params = {"query": sparql_query, "format": "json"}
    try:
        response = requests.get(endpoint_url, headers=headers, params=params)
    except:
        logging.info("SSL Error (Find Relation), Return None")
        return None

    if response.status_code == 200:
        data = response.json()
        if (
            "results" in data
            and "bindings" in data["results"]
            and data["results"]["bindings"]
        ):
            relation_list = []
            for result in data["results"]["bindings"]:
                relation = result["relationLabel"]["value"]
                logger.info(
                    f"Relation between {head_entity} and {tail_entity}: {relation}"
                )
                relation_list.append(relation.split("/")[-1])
            return relation_list
        else:
            logger.info(f"No relations found between {head_entity} and {tail_entity}.")
            return None
    else:
        logger.info(f"Error querying Wikidata: {response.status_code}")
        return None


def is_numeric_string(input_string):
    pattern = r"^\d+$"
    if re.match(pattern, input_string):
        return True
    else:
        return False


def filterEntity(entities):
    new_entities = []
    for entity in entities:
        mentions = entity["mentions"]
        if not is_numeric_string(mentions[0]):
            new_entities.append(entity)
    return new_entities


def parse_one_document(json_file, output_file, wiki_entities):
    start_time = time.perf_counter()
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)
        filtered_entities = filterEntity(wiki_entities)
        entities_num = len(filtered_entities)
        combinations_list = list(combinations([i for i in range(entities_num)], 2))
        data["triples_wiki"] = []

        for head_idx, tail_idx in tqdm(combinations_list):
            logger.info(f" Processing ({head_idx},{tail_idx}) ")
            head_mention_list = filtered_entities[head_idx]["mentions"]
            tail_mention_list = filtered_entities[tail_idx]["mentions"]
            head_idx, head_entity = getMentionID(head_mention_list)
            tail_idx, tail_entity = getMentionID(tail_mention_list)
            print("head entity:", head_entity)
            print("tail entity:", tail_entity)

            if not head_idx or not tail_idx:
                logger.info("Head Entity or Tail Entity are not in the database!")
                continue

            relation_idx = getRelation(
                head_idx, tail_idx, head_entity, tail_entity
            )  # list
            if relation_idx and relation_idx != []:
                relation_triples = relation_id_to_relation(
                    relation_idx, head_entity, tail_entity
                )  # list
                for triples in relation_triples:
                    data["triples_wiki"].append(triples)
    end_time = time.perf_counter()
    execution_time = end_time - start_time
    logger.info(f": Execution_time: {execution_time} seconds")

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)


def get_items(directory_path):
    # acquire all the files and folders in the directory
    all_items = os.listdir(directory_path)
    folder_names = [
        item for item in all_items if os.path.isdir(os.path.join(directory_path, item))
    ]
    return folder_names


def main(domain_dir, all_article_folders):
    for one_article_folder in all_article_folders:
        files = os.listdir(f"{domain_dir}/{one_article_folder}")
        if "EntitiesResults.json" not in files:
            print(f"{one_article_folder} has no EntitiesResults.json")
            continue
        if "TriplesResults_wiki.json" in files:
            print(f"{one_article_folder} has TriplesResults_wiki.json")
            continue
        wiki_entities = []
        with open(
            os.path.join(domain_dir, one_article_folder, "EntitiesResults.json"),
            "r",
            encoding="utf-8",
        ) as f:
            res_data = json.load(f)
        try:
            for _, value in res_data["grouped_entities"].items():
                wiki_entities.append({"mentions": value})
        except:
            print(f"no grouped_entities in {one_article_folder}")
        data_file = os.path.join(domain_dir, one_article_folder, "EntitiesResults.json")
        output_file = os.path.join(
            domain_dir, one_article_folder, "TriplesResults_wiki.json"
        )
        print(
            f"=====================Processing : {one_article_folder}==============================="
        )
        parse_one_document(data_file, output_file, wiki_entities)


if __name__ == "__main__":
    if len(os.sys.argv) != 2:
        print("Please provide the data directory path as an argument.")
        exit(1)
    data_dir = os.sys.argv[1]  # the path of raw articles
    # data_dir = ""
    domains = ["Universe"]
    for domain in domains:
        domain_dir = f"{data_dir}/{domain}"
        all_article_folders = get_items(domain_dir)
        main(domain_dir, all_article_folders)
