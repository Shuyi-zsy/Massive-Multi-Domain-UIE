import json
from collections import defaultdict

from eval.metric.metric import Metric
from copy import deepcopy


class REMetric(Metric):
    def __init__(self, match_mode="normal", metrics_list='f1,rouge'):
        super().__init__(match_mode, metrics_list)
        self.pred_num = 0
        self.gold_num = 0
        self.tp = 0
        self.fp = 0


    def compute_f1(self):
        result = {}
        result['总样本数'] = self.f1_cnt
        result['错误数'] = self.error
        result['P'] = self.safe_div(self.tp, self.pred_num)
        result['R'] = self.safe_div(self.tp, self.gold_num)
        result['F1'] = self.safe_div_(2 * result['P'] * result['R'], result['P'] + result['R'])
        return result


    def count_instance_f1(self, gold_list, pred_list):
        # import pdb;
        # pdb.set_trace()
        self.f1_cnt += 1
        gold_list = [tuple(it) for it in gold_list]
        pred_list = [tuple(it) for it in pred_list]
        if self.match_mode == 'set':
            gold_list = set(gold_list)
            pred_list = set(pred_list)
        dup_gold_list = deepcopy(gold_list)
        dup_pred_list = deepcopy(pred_list)

        self.pred_num += len(pred_list)
        self.gold_num += len(gold_list)
        print("***Gold***:",dup_gold_list)

        for pred in pred_list:
            if pred in dup_gold_list:
                self.tp += 1
                dup_gold_list.remove(pred)
                dup_pred_list.remove(pred)
            else:
                print("***Predict incorrect at ->", pred)

    def count_instance_f1_cluster(self, gold_list, pred_list, cluster):
        self.f1_cnt += 1
        gold_list = [tuple(it) for it in gold_list]
        pred_list = [tuple(it) for it in pred_list]
        self.pred_num += len(pred_list)
        self.gold_num += len(gold_list)
        print("***Gold***:", gold_list)

        def convert_format(orignal_format):
            '''convert format for considering mentions of entity'''
            new_format=defaultdict(list)
            for it in orignal_format:
                if it[1] not in new_format:
                    ht_pair=(it[0],it[2])
                    new_format[it[1]].append(ht_pair)
                else:
                    ht_pair = (it[0], it[2])
                    new_format[it[1]].append(ht_pair)
            return new_format

        def supplement_pair(current_relation, gold_dict, gold_cluster):
            # considering cluster to supplement gold re pair
            if current_relation in gold_dict:
                current_gold_pair = gold_dict[current_relation]  # [(),(),...]
            else:
                return gold_list
            new_gold_list = deepcopy(current_gold_pair)
            for gold_pair in current_gold_pair:
                if gold_pair[0] in gold_cluster:
                    for mention in gold_cluster[gold_pair[0]]:
                        new_pair = (mention, gold_pair[1])
                        new_gold_list.append(new_pair)
                if gold_pair[1] in gold_cluster:
                    for mention in gold_cluster[gold_pair[1]]:
                        new_pair = (gold_pair[0], mention)
                        new_gold_list.append(new_pair)
            return new_gold_list


        gold_dict=convert_format(gold_list)
        pred_dict=convert_format(pred_list)
        for pred in pred_dict.items():
            current_relation=pred[0]
            new_gold_pair=supplement_pair(current_relation, gold_dict, cluster)
            dup_new_gold_pair = deepcopy(new_gold_pair)
            current_pred_pair=pred[1]  # [(),(),...]
            for pred_pair in current_pred_pair:
                if pred_pair in dup_new_gold_pair:
                    self.tp += 1
                    dup_new_gold_pair.remove(pred_pair)
                else:
                    self.fp += 1
                    print("***Predict incorrect at ->", pred_pair)

