"""autoPipeline: get all mentions with both spacy and llm"""

import json
import os
import re
from openai import AzureOpenAI
import spacy
from tqdm import tqdm
from termcolor import colored
import time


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
            temperature=0.5,
        )
        message = response.choices[0].message.content
        return message


def get_title(data_file) -> str:
    """get the title of the article"""
    title = data_file.split(".")[0]
    # title = re.sub(r"(.+?)_\d+\.txt", "", data_file)
    return title


def get_content(data_file) -> str:

    def replace_special_characters(text):
        text = text.replace("’", "'")
        return text

    with open(data_file, "r", encoding="utf-8") as f:
        sentences_list = []
        for line in f:
            if line == "\n":
                continue
            line = replace_special_characters(line)
            sentences_list.append(line)
    return "".join(sentences_list)


def preprocess_article(domain_dir, one_article_file):
    """process the crawled data file to get the domain, title and doc"""
    title = get_title(one_article_file)
    one_article_path = domain_dir + "/" + one_article_file
    document = get_content(one_article_path)
    return title, document


def get_mentions_spacy(doc) -> dict:
    """get the mentions in the doc with the tool spacy"""
    mention_num = len(doc.ents)
    if mention_num > 0:
        mentions_dict = {}
        for ent in doc.ents:
            mention_text = ent.text
            if mention_text not in mentions_dict:
                mentions_dict[mention_text] = {
                    "label": ent.label_,
                    "position": [[ent.start, ent.end]],
                    "sentence_ids": [],
                }
            else:
                mentions_dict[mention_text]["position"].append([ent.start, ent.end])
            sentences = doc.sents
            for sent_id, sent in enumerate(sentences):
                if ent.start >= sent.start and ent.end <= sent.end:
                    if sent_id not in mentions_dict[mention_text]["sentence_ids"]:
                        mentions_dict[mention_text]["sentence_ids"].append(sent_id)
    else:
        print("No mentions in the doc.")
        mentions_dict = {}
    return mentions_dict


def get_spacy_mentions(document, nlp):
    spacy_mentions = []
    doc = nlp(document)
    mentions_dict = get_mentions_spacy(doc)
    for mention_content, mention_info in mentions_dict.items():
        spacy_mentions.append((mention_content, mention_info["label"]))
    return spacy_mentions


def llm_for_triples(document):
    """get triples from articles by llm directly"""
    generator = GeneratorGPT()
    instruction = (
        'You are an expert in document-level relationship extraction, both within and across sentences relationship. Please extract underlying relationship from the document. Please respond in the format of a JSON string as follows: [{"head": "head1", "relation": "relation1", "tail": "tail1"},...]. If you cannot find any relationship, please respond with an empty list.',
    )
    instruction_dict = {"instruction": instruction, "document": document}
    prompt = json.dumps(instruction_dict)
    response = generator.generate_response(prompt)
    return response


def llm_for_mentions_sent(document, nlp, rate_limit=1.0):
    instruction = "Please extract the entities in the sentence. Please response in the format of a JSON string as follows: [{'entity': 'entity1', 'type': 'type1'},...]. If you cannot find any entity, please respond with an empty list."
    generator = GeneratorGPT()
    doc = nlp(document)
    sentences = list(doc.sents)
    responses = []
    print("Extracting entities in each sentence using llm...")
    for sent in tqdm(sentences):
        sent_text = sent.text
        instruction_dict = {"instruction": instruction, "sentence": sent_text}
        prompt = json.dumps(instruction_dict)
        time.sleep(rate_limit)
        try:
            response = generator.generate_response(prompt)
            responses.append(response)
        except Exception as e:
            print(f"Error message: {e}")
            responses.append(None)  # Append None or an error message as a placeholder
    return responses


def llm_for_mentions(document):
    """get mentions with both spacy entity type"""
    generator = GeneratorGPT()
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
    ]
    instruction = (
        'You are an expert in document-level named entity recognition. Please extract entities belonging to any type in type_list from the document. Please respond in the format of a JSON string as follows: [{"entity": "entity1", "type": "type1"},...]. If you cannot find any entity with the type, please respond with an empty list.',
    )
    entity_type_dict = {}
    for i in range(len(entity_type_list)):
        entity_type_dict[entity_type_list[i]] = entity_type_list_explain[i]
    instruction_dict = {
        "instruction": instruction,
        "type_list": entity_type_dict,
        "document": document,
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


def triple_for_mention(triples_list):
    triple_mentions = []
    for triple in triples_list:
        if (triple["head"], "MISC") not in triple_mentions:
            triple_mentions.append((triple["head"], "MISC"))
        if (triple["tail"], "MISC") not in triple_mentions:
            triple_mentions.append((triple["tail"], "MISC"))
    return triple_mentions


def change_format(llm_mentions):
    type_mentions = []
    for mention in llm_mentions:
        type_mentions.append((mention["entity"], mention["type"]))
    return type_mentions


def get_all_mentions_outdate(spacy_mentions, type_mentions, triple_mentions):
    with_type_mentions = spacy_mentions + type_mentions
    with_type_mentions_dict = {}
    for mention in with_type_mentions:
        if mention[0] not in with_type_mentions_dict:
            with_type_mentions_dict[mention[0]] = mention[1]
    for mention in triple_mentions:
        if mention[0] not in with_type_mentions_dict:
            with_type_mentions.append(mention)
        else:
            continue
    entities = []
    for one in list(set(with_type_mentions)):
        entities.append({"mentions": [one[0]], "label": one[1]})
    return entities


def get_all_mentions(mentions1, mentions2, mentions3, mentions4) -> list:
    """get all mentions from different sources and duplicates are removed"""
    all_mentions = []

    def add_mentions(mentions):
        for mention in mentions:
            if mention not in all_mentions:
                all_mentions.append(mention)

    add_mentions(mentions1)
    add_mentions(mentions2)
    add_mentions(mentions3)
    add_mentions(mentions4)
    return all_mentions


def clean_spacy_mentions(spacy_mentions):
    """将 spacy_mentions 中的 mention 进行清理，去掉不需要的类型"""
    cleaned_mentions = []
    needed_types = [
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
    ]
    for mention in spacy_mentions:
        if mention[1] in needed_types:
            cleaned_mentions.append(mention)
    return cleaned_mentions


def clean_string(input_string):
    cleaned_string = re.sub(r"^the\s+", "", input_string, flags=re.IGNORECASE)
    cleaned_string = re.sub(r"^a\s+", "", cleaned_string, flags=re.IGNORECASE)
    cleaned_string = re.sub(r"^an\s+", "", cleaned_string, flags=re.IGNORECASE)
    cleaned_string = re.sub(r"'s$", "", cleaned_string, flags=re.IGNORECASE)
    cleaned_string = cleaned_string.strip()

    return cleaned_string


def post_process_mentions(mentions_list):
    res = []
    for one in mentions_list:
        content = clean_string(one[0])
        label = one[1]
        res.append((content, label))
    return list(set(res))


def get_items(directory_path):
    all_items = os.listdir(directory_path)
    folder_names = [
        item for item in all_items if os.path.isdir(os.path.join(directory_path, item))
    ]

    return folder_names


def post_process_sent(response_list):
    sent_mentions = []
    for one in response_list:
        one_list = post_process(one)
        if one_list:
            for one_mention in one_list:
                sent_mentions.append((one_mention["entity"], one_mention["type"]))
    return list(set(sent_mentions))


def main(domain, domain_directory, all_article_folders):
    print(colored(f"processing domain: {domain}", "magenta"))
    for one_article_folder in tqdm(all_article_folders):
        article_directory = os.path.join(domain_directory, one_article_folder)
        output_file = os.path.join(article_directory, "MentionsResults.json")
        if os.path.exists(output_file):
            print(f"File already exists: {output_file}")
            continue
        nlp = spacy.load("en_core_web_lg")
        article_file = [f for f in os.listdir(article_directory) if f.endswith(".txt")][
            0
        ]
        assert len([article_file]) == 1
        article_res = {"domain": domain}
        title, document = preprocess_article(article_directory, article_file)
        article_res["title"] = title
        article_res["document"] = document

        ###### spacy mentions ######
        print(colored(f"using spacy to get mentions for {title}", "green"))
        spacy_mentions = clean_spacy_mentions(get_spacy_mentions(document, nlp))
        new_spacy_mentions = post_process_mentions(spacy_mentions)
        article_res["spacy_mentions"] = new_spacy_mentions

        ###### llm/triples/mentions ######
        print(colored(f"using llm to get triples/mentions for {title}", "blue"))
        llm_triples_raw = llm_for_triples(document)
        article_res["llm_triples_raw"] = llm_triples_raw
        llm_triples = post_process(llm_triples_raw)
        article_res["llm_triples"] = llm_triples
        triple_mentions = triple_for_mention(llm_triples)
        new_triple_mentions = post_process_mentions(triple_mentions)
        article_res["triple_mentions"] = new_triple_mentions

        ###### llm/types/mentions ######
        print(colored(f"using llm to get types/mentions for {title}", "yellow"))
        llm_mentions_raw = llm_for_mentions(document)
        article_res["llm_mentions_raw"] = llm_mentions_raw
        llm_mentions = post_process(llm_mentions_raw)
        type_mentions = change_format(llm_mentions)
        new_type_mentions = post_process_mentions(type_mentions)
        article_res["type_mentions"] = new_type_mentions

        ###### llm/sentences/mentions ######
        print(colored(f"using llm to get sentence mentions for {title}", "red"))
        llm_mentions_sent_raw = llm_for_mentions_sent(document, nlp)
        article_res["llm_mentions_sent_raw"] = llm_mentions_sent_raw
        llm_mentions_sent = post_process_sent(llm_mentions_sent_raw)
        new_sentence_mentions = post_process_mentions(llm_mentions_sent)
        article_res["llm_mentions_sent"] = new_sentence_mentions

        ###### get all mentions ######
        all_mentions = get_all_mentions(
            new_spacy_mentions,
            new_triple_mentions,
            new_type_mentions,
            new_sentence_mentions,
        )
        article_res["all_mentions"] = all_mentions

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(article_res, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    if len(os.sys.argv) != 2:
        print("Please provide the data directory path as an argument.")
        exit(1)
    data_dir = os.sys.argv[1]  # the path of raw articles
    # data_dir = ""
    domains = ["Engineering"]
    for domain in domains:
        domain_res = []
        domain_directory = os.path.join(data_dir, domain)
        all_article_folders = get_items(domain_directory)
        main(domain, domain_directory, all_article_folders)
