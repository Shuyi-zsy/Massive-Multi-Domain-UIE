"""refine the mentions extracted in stage 1 of mentions.py, get the absolutly correct mentions"""

import json
import os
import spacy
from termcolor import colored
from openai import AzureOpenAI
import re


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


def get_items(directory_path):
    # acquire all the files and folders in the directory
    all_items = os.listdir(directory_path)
    folder_names = [
        item for item in all_items if os.path.isdir(os.path.join(directory_path, item))
    ]
    return folder_names


def get_all_mentions_list(all_mentions: list[list]) -> list:
    all_mentions_list = []
    lower_all_mentions = []
    for one in all_mentions:
        if one[0].lower() not in lower_all_mentions:
            all_mentions_list.append(one[0])
        lower_all_mentions.append(one[0].lower())
    return list(set(all_mentions_list))


def check_by_spacy(mentions, document):
    """use the spacy to check if the mention is in the document"""
    final_mentions = []
    nlp = spacy.load("en_core_web_lg")
    doc = nlp(document)
    for mention in mentions:
        if mention not in doc.text:
            print(f"{mention} is not in the document")
        else:
            final_mentions.append(mention)
    return final_mentions


def post_process(llm_response):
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


def post_process_outdate(raw_mentions) -> list:
    """post process the mentions"""
    # Regular expression to match the pattern
    pattern = re.compile(r"\d+\.\s+\*\*(.*?)\*\*\s+-\s+(Correct|Incorrect)\.?(.*)")
    # Extract mentions and their status
    try:
        mentions = pattern.findall(raw_mentions)
    except Exception as e:
        print(colored(f"Error: {e}", "red", attrs=["bold"]))
        return []
    processed_mention_list = []
    status_list = []
    additional_info_list = []
    refined_mentions_list = []
    for mention in mentions:
        extracted_mention, status, additional_info = mention
        processed_mention_list.append(extracted_mention.strip('"'))
        # print(f"Mention: {extracted_mention.strip()}")
        status_list.append(status)
        # print(f"Status: {status.strip()}")
        if additional_info.strip():
            additional_info_list.append(additional_info)
            # print(f"Additional Info: {additional_info.strip()}")
        else:
            additional_info_list.append("")
        # print("-" * 40)
    for mention, status, additional_info in zip(
        processed_mention_list, status_list, additional_info_list
    ):
        if status == "Correct":
            refined_mentions_list.append(clean_string(mention))

    return list(set(refined_mentions_list))


def compare(refined_mentions, annotated_mentions):
    """compare the refined mentions with the annotated mentions"""
    if len(refined_mentions) == 0:
        print("No refined mentions")
    else:
        correct_list = []
        incorrect_list = []
        for mention in refined_mentions:
            if mention in annotated_mentions:
                correct_list.append(mention)
            else:
                incorrect_list.append(mention)
        print(
            colored(
                f"Correct rate: {len(correct_list) / len(refined_mentions):.2f}",
                "green",
            )
        )
        print(f"Correct mentions: {correct_list}")
        print(f"Incorrect mentions: {incorrect_list}")
        print("-" * 40)


def refine_mentions_llm(mentions, document):
    generator = GeneratorGPT()
    """refine the mentions using llm"""
    instruction = "I have a piece of text and a list of entity extracted from it. I need you to help me determine whether each entity is a correct entity extracted from the text. If it is correct, please mark it as “Correct” and identify the type of the entity. If it is not correct, please mark it as “Incorrect” and explain the issue (e.g., spelling error, incomplete, does not match the text, etc.)."
    format = 'The format of the response should in a json format. For each entity it should be {"entity": "entity1", "status": Correct, "type": "type1"} or {"entity": "entity1", "status": Incorrect, "reason":"reason"}'
    definitons = "An entity is a specific item, object, or concept that has distinct and significant meaning within the context of the text. Examples include names of people, organizations, locations, dates, events, and other specific items. For the purpose of Named Entity Recognition (NER), a correct entity must: 1. Accurately represent the entity: The content should clearly and precisely refer to the entity it represents. 2. Match the text exactly: The content must appear in the text exactly as it is written, including case sensitivity, punctuation, and spacing. 3. Be contextually relevant: The content should be relevant and meaningful within the context of the text."
    text = document
    mentions = json.dumps(mentions)
    prompt_dict = {
        "instruction": instruction,
        "format": format,
        "definitions": definitons,
        "text": text,
        "mentions": mentions,
    }
    prompt = json.dumps(prompt_dict)
    response = generator.generate_response(prompt)
    return response


def clean_string(input_string):
    cleaned_string = re.sub(r"^the\s+", "", input_string, flags=re.IGNORECASE)
    cleaned_string = re.sub(r"^a\s+", "", cleaned_string, flags=re.IGNORECASE)
    cleaned_string = re.sub(r"^an\s+", "", cleaned_string, flags=re.IGNORECASE)
    cleaned_string = re.sub(r"'s$", "", cleaned_string, flags=re.IGNORECASE)
    cleaned_string = cleaned_string.strip()

    return cleaned_string


def process_annotated_mentions(annotated_file):
    """process the annotated mentions by human for only the correct mentions, ignore the clusters"""
    annotated_mention_list = []
    with open(annotated_file, "r", encoding="utf-8") as f:
        data = json.load(f)
        for key, one in data.items():
            answers_dict = one["answers"][0]
            the_mention = one["mention"]
            answers = answers_dict["Answers"]
            pattern = r"new_mention_(\d+)"
            for one_answer_dict in answers:
                for key, value in one_answer_dict.items():
                    if key == "mention.Correct" and value == "true":
                        annotated_mention_list.append(clean_string(the_mention))
                    if key == "mention.Incorrect":
                        continue
                    if re.match(pattern, key):
                        annotated_mention_list.append(clean_string(value))
    return list(set(annotated_mention_list))


def post_process_refine(entities_info) -> list:
    final_entities = []
    for one in entities_info:
        if one["status"] == "Correct":
            final_entities.append(clean_string(one["entity"]))
    return list(set(final_entities))


def main(domain_directory, all_article_folders):
    for one_article_folder in all_article_folders:
        files = os.listdir(f"{domain_directory}/{one_article_folder}")
        # ckeck if the article is ready for stage 2
        if "MentionsResults.json" not in files:
            print(f"{one_article_folder} has no MentionsResults.json")
            continue
        if "MentionsResults_Refined.json" in files:
            print(f"{one_article_folder} has MentionsResults_Refined.json")
            continue

        # load the mentions extracted in stage 1
        with open(
            os.path.join(domain_directory, one_article_folder, "MentionsResults.json"),
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)
            document = data["document"]
            title = data["title"]
            new_all_mentions = get_all_mentions_list(data["all_mentions"])
            all_mentions = check_by_spacy(new_all_mentions, document)
            refine_mentions_raw = refine_mentions_llm(all_mentions, document)
            new_data = {
                "domain": data["domain"],
                "title": title,
                "document": document,
                "llm_refined_mentions": refine_mentions_raw,
            }
            refined_res = post_process(refine_mentions_raw)
            refined_res = post_process_refine(refined_res)
            new_data["refined_mentions"] = refined_res
            with open(
                os.path.join(
                    domain_directory, one_article_folder, "MentionsResults_Refined.json"
                ),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(new_data, f, indent=4, ensure_ascii=False)
            print(
                colored(
                    f"the number of refined mentions in {title}: {len(refined_res)}",
                    "green",
                )
            )


if __name__ == "__main__":
    if len(os.sys.argv) != 2:
        print("Please provide the data directory path as an argument.")
        exit(1)
    data_dir = os.sys.argv[1]  # the path of raw articles
    # data_dir = ""
    domain = "Business"  # modify the domain
    domain_directory = f"{data_dir}/{domain}"
    all_article_folders = get_items(domain_directory)
    main(domain_directory, all_article_folders)
