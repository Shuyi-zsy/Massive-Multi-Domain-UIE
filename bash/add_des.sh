# Description: This script is used to add description to test data.

domains=("Communication" "Business" "Society" "Politics" "Internet" "Human_behavior" "Government" "Entertainment" "Energy" "Academic_disciplines" "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge" "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Culture" "Economy")
#domains=("Business")
input_file="test_split8.json"
output_file="test_split8_guidelines.json"
des_file="descriptions.json"

domains_str="${domains[*]}"
data_dir="/MMUIE/Data"
dataset="wiki_v1_onlytest"
python preprocess_eval_utils/add_descriptions.py ${data_dir} ${dataset} "${domains_str}" ${input_file} ${output_file} ${des_file}