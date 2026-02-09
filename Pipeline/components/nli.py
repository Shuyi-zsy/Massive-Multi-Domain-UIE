# !usr/bin/env python
# -*- coding:utf-8 _*-

import os
import sys
import re
import torch
import json
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
)
from argparse import ArgumentParser

device = torch.device("cuda")
model = AutoModelForSequenceClassification.from_pretrained(
    "cross-encoder/nli-deberta-v3-base"
)
tokenizer = AutoTokenizer.from_pretrained("sileod/deberta-v3-large-tasksource-nli")
model.to(device)


def get_entities(entities_dict):
    entities_list = []
    for one_dict in entities_dict:
        mentions = one_dict["mentions"]
        for mention in mentions:
            entities_list.append(mention)
    return entities_list


def get_nli_res(premises_list, hypothesises_list):
    features = tokenizer(
        premises_list,
        hypothesises_list,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    features = {k: v.to(device) for k, v in features.items()}

    model.eval()
    with torch.no_grad():
        scores = model(**features).logits
        label_mapping = ["contradiction", "entailment", "neutral"]
        max_scores, max_indices = torch.max(scores, dim=1)
        contradiction_scores = scores[:, 0]
        entailment_scores = scores[:, 1]
        # neutral_scores = scores[:, 2]
        max_scores_all = entailment_scores - contradiction_scores
        entailment_indices = (max_indices == 1).nonzero(as_tuple=True)[0]
        if entailment_indices.numel() > 0:
            max_score_in_entailment = max_scores_all[entailment_indices].max()
            max_score_index = (max_scores_all == max_score_in_entailment).nonzero(
                as_tuple=True
            )[0][0]
            row_with_max_score = max_score_index.item()
            return row_with_max_score, max_score_in_entailment.item()
        else:
            return None, None


def get_final_triple_llm(
    rel_list, triple, rel_id, max_score, rel_id_reverse, max_score_reverse
):
    if max_score is not None and max_score_reverse is not None:
        if max_score < max_score_reverse:
            ans = {
                "head": triple["head"],
                "relation": rel_list[rel_id_reverse],
                "tail": triple["tail"],
            }
        else:
            ans = {
                "head": triple["head"],
                "relation": rel_list[rel_id],
                "tail": triple["tail"],
            }
    elif max_score is not None:
        ans = {
            "head": triple["head"],
            "relation": rel_list[rel_id],
            "tail": triple["tail"],
        }
    elif max_score_reverse is not None:
        ans = {
            "head": triple["head"],
            "relation": rel_list[rel_id_reverse],
            "tail": triple["tail"],
        }
    else:
        ans = None
    return ans


def post_process_triple(triples, entities) -> list:
    """make sure the head and tail in triples are in entities, and the relation in labelSet"""
    new_triples = []
    for triple in triples:
        if triple["head"] in entities and triple["tail"] in entities:
            new_triples.append(triple)
    return new_triples


def post_process_triple1(
    triples,
    entities,
    labelSet,
    final_triple_llm,
) -> list:
    """make sure the head and tail in triples are in entities, and the relation in labelSet"""
    new_triples = []
    for triple in triples:
        if triple["head"] in entities and triple["tail"] in entities:
            if triple["relation"] not in labelSet:
                new_triples.append(triple)
            else:
                final_triple_llm.append(triple)
    return new_triples


def deduplication_triple(triples):
    seen = set()
    unique_dicts = []
    for d in triples:
        dict_tuple = frozenset(d.items())
        if dict_tuple not in seen:
            unique_dicts.append(d)
            seen.add(dict_tuple)
    return unique_dicts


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


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--data_dir", default="D:\\DocUIE\\wikiData", help="Path to the data directory"
    )
    parser.add_argument("--domain", default="Universe", help="Domain name")
    parser.add_argument(
        "--input", default="TriplesResults_llm.json", help="Path to the input file"
    )
    parser.add_argument(
        "--input1", default="MentionsResults.json", help="Path to the input file"
    )
    parser.add_argument(
        "--input2",
        default="EntitiesResults_final_annotated.json",
        help="Path to the input file",
    )
    parser.add_argument(
        "--allNli",
        default="D:/DocUIE/autoPipeline/components/nli.json",
        help="Path to the Nli file",
    )
    parser.add_argument(
        "--domainLabel",
        default="Domain_schema.json",
        help="Path to the domain label file",
    )
    parser.add_argument(
        "--output", default="nli_res.json", help="Path to the output file"
    )
    args = parser.parse_args()

    with open(os.path.join(args.data_dir, args.domain, args.domainLabel), "r") as f:
        domain_labels = json.load(f)
        domain_rels = list(domain_labels.keys())
    rel_list = domain_rels
    rel_natural_list = []
    with open(args.allNli, "r") as f:
        all_nli = json.load(f)
        for rel in rel_list:
            rel_natural_list.append(all_nli[rel]["nli"])

    domain_dir = os.path.join(args.data_dir, args.domain)
    all_article_folders = os.listdir(domain_dir)
    ####### begin to deal with one article ########
    print("begin to deal with articles in domain:", args.domain)
    for one in tqdm(all_article_folders):
        if not os.path.isdir(os.path.join(domain_dir, one)):
            continue
        output_file = os.path.join(domain_dir, one, args.output)
        if os.path.exists(output_file):
            continue
        input_file1 = os.path.join(domain_dir, one, args.input1)
        with open(input_file1, "r") as f1:
            data_info1 = json.load(f1)
            triples1 = data_info1["llm_triples"]
        input_file2 = os.path.join(domain_dir, one, args.input2)
        with open(input_file2, "r") as f2:
            data_info2 = json.load(f2)
            entities_dict = data_info2["entities"]
            entities = get_entities(entities_dict)
        triples1 = post_process_triple(triples1, entities)

        input_file = os.path.join(domain_dir, one, args.input)
        with open(input_file, "r") as f:
            data_info = json.load(f)
            labelSet = data_info["domain_labelSet"]
            triples_raw = data_info["triples_llm_raw"]
            triples_llm = post_process(triples_raw)
            final_triple_llm = []
            triples = post_process_triple1(
                triples_llm, entities, labelSet, final_triple_llm
            )
            triples.extend(triples1)
            for triple in triples:
                premises = []
                premise = " ".join([triple["head"], triple["relation"], triple["tail"]])
                hypothesises = []
                for rel_natural in rel_natural_list:
                    str2 = rel_natural.replace("subject", triple["head"])
                    hypothesis = str2.replace("object", triple["tail"])
                    premises.append(premise)
                    hypothesises.append(hypothesis)
                rel_id, max_score = get_nli_res(premises, hypothesises)
                hypothesises_reverse = []
                for rel_natural in rel_natural_list:
                    str2 = rel_natural.replace("subject", triple["tail"])
                    hypothesis = str2.replace("object", triple["head"])
                    hypothesises_reverse.append(hypothesis)
                rel_id_reverse, max_score_reverse = get_nli_res(
                    premises, hypothesises_reverse
                )
                final_ans = get_final_triple_llm(
                    rel_list,
                    triple,
                    rel_id,
                    max_score,
                    rel_id_reverse,
                    max_score_reverse,
                )
                if final_ans:
                    final_triple_llm.append(final_ans)
            # dedup_final_triple_llm = deduplication(final_triple_llm)
            dedup_final_triple_llm = deduplication_triple(final_triple_llm)
            data_info["triples_nli"] = dedup_final_triple_llm
            with open(output_file, "w") as out_f:
                json.dump(data_info, out_f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    main()
