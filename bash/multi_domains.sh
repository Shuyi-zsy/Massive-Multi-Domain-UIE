# Description: This script is used to merge dev and train data of all domains to construct mixed data for fine-tuning the model.

# 34 domains
#domains=("Communication" "Society" "Politics" "Internet" "Human_behavior" "Government" "Entertainment" "Energy" "Academic_disciplines" "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge" "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Business" "Culture" "Economy")
# 34 domains + ReDocRED + DWIE + SciERC
domains=("ReDocRED" "DWIE" "SciERC" "Communication" "Society" "Politics" "Internet" "Human_behavior" "Government" "Entertainment" "Energy" "Academic_disciplines" "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge" "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Business" "Culture" "Economy")
# ReDocRED + DWIE + SciERC
#domains=("ReDocRED" "DWIE" "SciERC")

dev_data_file="dev_split8_withPre.json"
train_data_file="train_split8_withPre.json"
output_file="split8_withPre_all_1.json"

domains_str="${domains[*]}"
data_dir="D:/projects/IE/Data/MMUIE"
python preprocess_eval_utils/construct_multi_domain.py ${data_dir} "${domains_str}" ${train_data_file} ${dev_data_file} ${output_file}