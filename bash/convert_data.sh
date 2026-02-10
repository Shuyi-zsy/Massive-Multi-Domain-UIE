# domains=("Communication" "Politics" "Internet" "Human_behavior" "Government" "Entertainment" "Energy" "Academic_disciplines" "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge" "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Business" "Culture" "Economy" "Society")
domain="Society"  # Domain to be processed, chosen from the list of domains in MMUIE
split_num=8  # Number of splits for the dataset
## convert data format for testing of NER task
python preprocess_eval_utils/convert_func.py \
  --src_path "/MMUIE/Data/MMUIE/${domain}/NER/test_processed.json"  \
  --tgt_path "/MMUIE/Data/MMUIE/${domain}/NER/test_split${split_num}.json" \
  --schema_path "/MMUIE/Data/MMUIE/${domain}/NER/schema.json" \
  --language en \
  --task NER \
  --split_num ${split_num} \
  --random_sort \
  --split test

## convert data format for training of NER task
python preprocess_eval_utils/convert_func.py \
  --src_path "/MMUIE/Data/MMUIE/${domain}/NER/test_processed.json"  \
  --tgt_path "/MMUIE/Data/MMUIE/${domain}/NER/test_split${split_num}.json" \
  --schema_path "/MMUIE/Data/MMUIE/${domain}/NER/schema.json" \
  --language en \
  --task NER \
  --split_num ${split_num} \
  --random_sort \
  --split train

## convert data format for testing of RE task
python preprocess_eval_utils/convert_func.py \
  --src_path "/MMUIE/Data/MMUIE/${domain}/RE/test_processed.json"  \
  --tgt_path "/MMUIE/Data/MMUIE/${domain}/RE/test_split${split_num}.json" \
  --schema_path "/MMUIE/Data/MMUIE/${domain}/RE/schema.json" \
  --language en \
  --task RE \
  --split_num ${split_num} \
  --random_sort \
  --split test

## convert data format for training of RE task
python preprocess_eval_utils/convert_func.py \
  --src_path "/MMUIE/Data/MMUIE/${domain}/RE/test_processed.json"  \
  --tgt_path "/MMUIE/Data/MMUIE/${domain}/RE/test_split${split_num}.json" \
  --schema_path "/MMUIE/Data/MMUIE/${domain}/RE/schema.json" \
  --language en \
  --task RE \
  --split_num ${split_num} \
  --random_sort \
  --split train
