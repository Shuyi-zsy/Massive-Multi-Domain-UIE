# For evaluating the results of IE tasks, you can use the following commands.
#domains=("Communication")
# 34 domains + ReDocRED + DWIE + SciERC
#domains=("Communication" "Society" "Politics" "Internet" "Human_behavior" "Government" "Entertainment" "Energy" "Academic_disciplines" "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge" "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Business" "Culture" "Economy")
# "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge"
# "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Business" "Culture" "Economy"
# ReDocRED + DWIE + SciERC
#domains=("DWIE" "ReDocRED" "SciERC")
domains=("DWIE")

for domain in "${domains[@]}"; do
  echo "Evaluating domain: $domain"

  # Evaluate NER results
#  python preprocess_eval_utils/eval_func.py \
#   --path D:/projects/IE/Results/${domain}/NER/llama3_8b_scratch_three.json \
#   --task NER \

  # Evaluate NER.coref results
#  python preprocess_eval_utils/eval_func.py \
#   --path D:/projects/IE/Results/${domain}/NER/llama3_8b_scratch_three.json \
#   --task NER \
#   --new_ner True

  # Evaluate RE results
  python preprocess_eval_utils/eval_func.py \
    --path /d/projects/IE/Results/${domain}/RE/qwen3_8b_scratch_all_3000steps.json \
    --task RE \

  # Evaluate RE.coref results wiht GT
#  python preprocess_eval_utils/eval_func.py \
#    --path D:/projects/IE/Results/${domain}/RE/langextract_results.json \
#    --task RE \
#    --cluster_file D:/projects/IE/Data/MMUIE/${domain}/NER/gold_cluster.json

  # Evaluate RE.coref results
#  python preprocess_eval_utils/eval_func.py \
#    --path D:/projects/IE/Results/${domain}/RE/llama3_8b_scratch_three.json \
#    --task RE \
#    --ner_result D:/projects/IE/Results/${domain}/NER/llama3_8b_scratch_three.json
done