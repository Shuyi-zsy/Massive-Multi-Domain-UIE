import json
import sys

def construct_cluster(input, output):
    all_data = {}
    with open(input, "r", encoding="utf-8") as f:
        for line in f:
            coref_dict = {}
            one_data = json.loads(line)
            cur_id = one_data["id"]
            label = json.loads(one_data["label"])
            for one_entity in label:
                mention_list = one_entity["entity"]
                if len(mention_list) > 1:
                    for mention in mention_list:
                        dup_mention_list = mention_list.copy()
                        dup_mention_list.remove(mention)
                        coref_dict[mention] = dup_mention_list
                else:
                    coref_dict[mention_list[0]] = []
            all_data[cur_id] = coref_dict
    with open(output, "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False)



if __name__ == "__main__":
    # if len(sys.argv) != 3:
    #     print("Usage: python construct_cluster.py <input_file> <output_file>")
    #     sys.exit(1)

    # input_file = sys.argv[1]
    # output_file = sys.argv[2]
    domains=["Communication", "Society", "Politics", "Internet", "Human_behavior", "Government", "Entertainment", "Energy", "Academic_disciplines", "Education", "Engineering", "Food_and_drink", "Geography", "Health", "History", "Humanities", "Information", "Knowledge", "Language", "Law", "Life", "Mathematics", "Military", "Nature", "People", "Philosophy", "Religion", "Science", "Sports", "Technology", "Universe", "Business", "Culture", "Economy"]
    for domain in domains:
        input_file = f"MMUIE/{domain}/NER/test_split8.json"
        output_file = f"MMUIE/{domain}/NER/gold_cluster.json"

        construct_cluster(input_file, output_file)