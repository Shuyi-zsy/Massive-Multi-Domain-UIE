# Description: This script is used to merge RE and NER data to construct train and dev data of each domain for fine-tuning the model.
# 34 domains
#domains=("Communication" "Society" "Politics" "Internet" "Human_behavior" "Government" "Entertainment" "Energy" "Academic_disciplines" "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge" "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Business" "Culture" "Economy")
# 34 domains + ReDocRED + DWIE + SciERC
#domains=("Communication" "Society" "Politics" "Internet" "Human_behavior" "Government" "Entertainment" "Energy" "Academic_disciplines" "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge" "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Business" "Culture" "Economy" "ReDocRED" "DWIE" "SciERC")
# ReDocRED + DWIE + SciERC
domains=("ReDocRED" "DWIE" "SciERC")

dev_data_file="dev_split8.json"
train_data_file="train_split8.json"

for domain in "${domains[@]}"
do
    echo "Processing domain: ${domain}"
    domain_dir="D:/projects/IE/Data/MMUIE/${domain}"
    python preprocess_eval_utils/merge_re_ner.py ${domain_dir} ${train_data_file} ${dev_data_file}
done
echo "Merging completed for all domains."

