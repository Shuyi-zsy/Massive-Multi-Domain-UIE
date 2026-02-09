# coding=utf-8
import json
import os
import sys
from copy import deepcopy

# from tqdm import tqdm

sys.path.append("./")
import argparse
from collections import defaultdict
from eval.metric import get_metric
from eval.extracter import get_extracter
from convert.utils.constant import NER, RE




def convert_kg(outputs, task):
    kgs = []
    if task == NER:
        for it in outputs:
            if type(it["entity"]) == str:
                kgs.append((it["entity"], it["entity_type"]))
            elif type(it["entity"]) == list:
                for iit in it["entity"]:
                    kgs.append((iit, it["entity_type"]))
    elif task == RE:
        for it in outputs:
            kgs.append((it.get("head", ""), it.get("relation", ""), it.get("tail", "")))
    return kgs


def deal_cluster(cluster_file):
    with open(cluster_file, "r", encoding='utf-8') as f:
        text_cluster = json.load(f)
    return text_cluster


def get_ner_result(ner_result_file):
    mapper = defaultdict(dict)
    text_cluster = {}
    with open(ner_result_file, "r", encoding='utf-8') as reader:
        for line in reader:
            data = json.loads(line)
            # iid = data.get('source', 'None') + data['id']
            iid = data["id"]
            if iid in mapper:
                if "</think>" in data["output"]:
                    data["output"] = data["output"].split("</think>")[-1].strip()
                mapper[iid]["output"].append(data["output"])
            else:
                # data['instruction'] = re.sub("True","true", data['instruction'])
                instr = json.loads(data["instruction"])
                inpt = instr["input"]
                mapper[iid] = {
                    "output": [
                        data["output"],
                    ],
                    "label": json.loads(data["label"]),
                    "source": data.get("source", "None"),
                    "input": inpt,
                }
    for key, value in mapper.items():
        text_cluster[key] = value["output"]
    return text_cluster


def get_cluster(ner_result):
    pass


def evaluate(options):
    extracter_class = get_extracter(
        options.task
    )  # <class 'eval.extracter.ee_extracter.EEExtracter'>
    metric_class = get_metric(options.task)  # <class 'eval.metric.ee_metric.EEMetric'>

    mapper = defaultdict(dict)

    with open(options.path, "r", encoding='utf-8') as reader:
        for line in reader:
            data = json.loads(line)
            # iid = data.get('source', 'None') + data['id']
            iid = data["id"]
            if iid in mapper:
                if "</think>" in data["output"]:
                    curr_output = data["output"].split("</think>")[-1].strip()
                    mapper[iid]["output"].append(curr_output)
                else:
                    mapper[iid]["output"].append(data["output"])
            else:
                # data['instruction'] = re.sub("True","true", data['instruction'])
                instr = json.loads(data["instruction"])
                inpt = instr["input"]
                if "</think>" in data["output"]:
                    data["output"] = data["output"].split("</think>")[-1].strip()
                # import pdb; pdb.set_trace()
                mapper[iid] = {
                    "output": [
                        data["output"],
                    ],
                    "label": json.loads(data["label"]),
                    "source": data.get("source", "None"),
                    "input": inpt,
                }

    if options.sort_by != "":
        cate_set = set()
        for key, record in mapper.items():
            cate_set.add(record[options.sort_by])
        cate_dict = {}
        for cate in cate_set:
            cate_dict[cate] = metric_class(options.match_mode, options.metrics_list)
    total_counter = metric_class(options.match_mode, options.metrics_list)

    texts_cluster = {}
    if options.cluster_file:
        texts_cluster = deal_cluster(options.cluster_file)
    if options.ner_result:
        texts_cluster = get_ner_result(options.ner_result)

    find_cluster_num = 0
    extracter = extracter_class()
    # import pdb; pdb.set_trace()
    for (
        key,
        value,
    ) in (
        mapper.items()
    ):  # 'IEPile_format207...', dict_keys(['output', 'label', 'source', 'input'])
        # each example
        print("=================================================")
        # print("***Input***:", value['input'])
        preds = value["output"]
        # import pdb; pdb.set_trace()
        # print("***Raw Predictions***:", preds)
        # import pdb; pdb.set_trace()
        label = value["label"]
        cluster_dict = ""
        if options.cluster_file:
            cluster_dict = texts_cluster[key]

        if options.ner_result:
            print("key:", key)
            ner_result = texts_cluster[key]
            cluster_dict = {}
            for one in ner_result:
                try:
                    if isinstance(json.loads(one), dict):
                        for key, value in json.loads(one).items():
                            for one_entity in value:
                                if len(one_entity) > 1:
                                    find_cluster_num += 1
                                for one_mention in one_entity:
                                    dup_one_entity = deepcopy(one_entity)
                                    dup_one_entity.remove(one_mention)
                                    if dup_one_entity:
                                        cluster_dict[one_mention] = dup_one_entity
                                    else:
                                        cluster_dict[one_mention] = []
                except:
                    continue

        converted_preds = []
        if options.new_ner:
            for it in preds:
                flag, out_rst = extracter.extract_new_ner(it)
                converted_preds.extend(out_rst)
            label_kgs = []
            for one_entity in label:
                label_kgs.append((one_entity["entity"], one_entity["entity_type"]))
            # print("***Predictions***:", converted_preds)
            # print("***Labels***:", label_kgs)

        else:
            for it in preds:
                flag, out_rst = extracter.extract(
                    it
                )  # True/False, [('Republican', 'Group'), ('Democratic', 'Group')]
                if not flag:
                    if options.sort_by:
                        cate_dict[value[options.sort_by]].count_error()
                    total_counter.count_error()
                converted_preds.extend(
                    out_rst
                )  # concat [('Republican', 'Group'), ('Democratic', 'Group'), ('Bob Jones University', 'Educational')]
            label_kgs = convert_kg(label, options.task)
            # print("***Predictions***:", converted_preds)

        if options.sort_by:
            cate_dict[value[options.sort_by]].count_instance(
                gold_list=label_kgs, pred_list=converted_preds
            )
        total_counter.count_instance(
            gold_list=label_kgs, pred_list=converted_preds, cluster=cluster_dict
        )

    # import pdb;
    # pdb.set_trace()
    cate_results = {}
    if options.sort_by:
        cate_dict = dict(sorted(cate_dict.items()))
        for key, cate_counter in cate_dict.items():
            cate_results[key] = cate_counter.compute()
    total_result = total_counter.compute()

    all_result = {}
    all_result["total"] = total_result
    for key, value in cate_results.items():
        all_result[key] = value
    print(all_result)
    json.dump(all_result, open(options.out_path, "w", encoding='utf-8'), ensure_ascii=False, indent=4)

    print("find_cluster_num:", find_cluster_num)


def main():
    parse = argparse.ArgumentParser()
    parse.add_argument(
        "--path",
        type=str,
        default="/scratch2/nlp/UIE/results/Re-DocRED/RE/llama3_8b_ft.json",
    )
    parse.add_argument(
        "--task",
        type=str,
        default="RE",
        choices=["NER", "RE"],
    )
    parse.add_argument("--language", type=str, default="en", choices=["zh", "en"])
    parse.add_argument("--NAN", type=str, default="")
    parse.add_argument("--prefix", type=str, default="")
    parse.add_argument("--sort_by", type=str, default="")
    parse.add_argument("--match_mode", type=str, default="normal")
    parse.add_argument("--metrics_list", type=str, default="f1")
    parse.add_argument("--cluster_file", type=str, default="")
    parse.add_argument("--ner_result", type=str, default="")
    parse.add_argument("--new_ner", type=bool, default=False)
    options = parse.parse_args()

    dname = os.path.dirname(options.path)
    fname = os.path.basename(options.path)
    os.makedirs(os.path.join(dname, "output_msg"), exist_ok=True)
    if options.new_ner:
        fname = fname.split(".")[0] + "_coref" + ".json"
    if options.ner_result != "":
        fname = fname.split(".")[0] + "_coref" + ".json"
    if options.cluster_file != "":
        fname = fname.split(".")[0] + "_coref_gt" + ".json"
    options.out_path = os.path.join(dname, "output_msg", fname)
    # import pdb;
    # pdb.set_trace()
    evaluate(options)


if __name__ == "__main__":
    main()
