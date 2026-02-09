import json
import sys
import os


def merge_json_files(output_dir, domains, train_file, dev_file, output_file):
    os.makedirs(output_dir, exist_ok=True)
    train_output_file = "train_"+ output_file
    dev_output_file = "dev_" + output_file
    output_train_file_path = os.path.join(output_dir, train_output_file)
    output_dev_file_path = os.path.join(output_dir, dev_output_file)
    with open(output_train_file_path, "w", encoding="utf-8") as train_out:
        for domain in domains:
            if domain in ["ReDocRED", "DWIE", "SciERC"]:
                train_file = "train_split8.json"
            train_file_path = os.path.join(output_dir, domain, train_file)
            if not os.path.exists(train_file_path):
                print(f"Warning: File {train_file_path} does not exist. Skipping...")
                continue
            with open(train_file_path, "r", encoding="utf-8") as train_file1:
                for line in train_file1:
                    data = json.loads(line)
                    # data["source"] = domain
                    train_out.write(json.dumps(data, ensure_ascii=False) + "\n")
    print(f"Construct train data finished.")

    with open(output_dev_file_path, "w", encoding="utf-8") as dev_out:
        for domain in domains:
            if domain in ["ReDocRED", "DWIE", "SciERC"]:
                dev_file = "dev_split8.json"
            dev_file_path = os.path.join(output_dir, domain, dev_file)
            if not os.path.exists(dev_file_path):
                print(f"Warning: File {dev_file_path} does not exist. Skipping...")
                continue
            with open(dev_file_path, "r", encoding="utf-8") as dev_file1:
                for line in dev_file1:
                    data = json.loads(line)
                    # data["source"] = domain
                    dev_out.write(json.dumps(data, ensure_ascii=False) + "\n")
    print(f"Construct dev data finished.")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print(sys.argv[2])
        print(
            "Usage: python construct_multi_domain.py <output_dir> <domains> <train_file> <dev_file>"
        )
        sys.exit(1)

    data_dir = sys.argv[1]
    print(sys.argv[2])
    domains = sys.argv[2].split()
    train_file = sys.argv[3]
    dev_file = sys.argv[4]
    out_file = sys.argv[5]

    merge_json_files(data_dir, domains, train_file, dev_file, out_file)
