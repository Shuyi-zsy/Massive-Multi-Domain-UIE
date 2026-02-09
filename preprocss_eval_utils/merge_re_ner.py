import json
import sys
import os


def merge_json_files(domain, train_file, dev_file):
    domain_name = domain.split("/")[-1]
    re_train_file_path = os.path.join(domain, "RE", train_file)
    ner_train_file_path = os.path.join(domain, "NER", train_file)
    re_dev_file_path = os.path.join(domain, "RE", dev_file)
    ner_dev_file_path = os.path.join(domain, "NER", dev_file)

    dev_output_file = os.path.join(domain, dev_file)
    train_output_file = os.path.join(domain, train_file)

    input_files = [
        re_train_file_path,
        ner_train_file_path,
        re_dev_file_path,
        ner_dev_file_path,
    ]
    for input_file in input_files:
        if not os.path.exists(input_file):
            print(f"Warning: File {input_file} does not exist. Skipping...")
            return

    # merge for train file
    with open(train_output_file, "w", encoding="utf-8") as train_out:
        with open(ner_train_file_path, "r", encoding="utf-8") as ner_train_file:
            for line in ner_train_file:
                data = json.loads(line)
                data["source"] = domain_name
                train_out.write(json.dumps(data, ensure_ascii=False) + "\n")

        with open(re_train_file_path, "r", encoding="utf-8") as re_train_file:
            for line in re_train_file:
                data = json.loads(line)
                data["source"] = domain_name
                train_out.write(json.dumps(data, ensure_ascii=False) + "\n")
    # merge for dev file
    with open(dev_output_file, "w", encoding="utf-8") as dev_out:
        with open(ner_dev_file_path, "r", encoding="utf-8") as ner_dev_file:
            for line in ner_dev_file:
                data = json.loads(line)
                data["source"] = domain_name
                dev_out.write(json.dumps(data, ensure_ascii=False) + "\n")

        with open(re_dev_file_path, "r", encoding="utf-8") as re_dev_file:
            for line in re_dev_file:
                data = json.loads(line)
                data["source"] = domain_name
                dev_out.write(json.dumps(data, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python mix_data.py <domain> <train_file> <dev_file> <output_dir>")
        sys.exit(1)

    domain_dir = sys.argv[1]
    train_file = sys.argv[2]
    dev_file = sys.argv[3]

    merge_json_files(domain_dir, train_file, dev_file)
