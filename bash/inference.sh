#!/bin/bash
#SBATCH -J ie_all_datasets
#SBATCH -o ./msg_out/qwen3_8b_infer2.out
#SBATCH -p HGX,DGX
#SBATCH --qos=lv0b
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 48:00:00
#SBATCH --gres=gpu:4
#SBATCH --mem=160G
#SBATCH --account=research

module add cuda11.8/toolkit/11.8.0

# 34 domains + ReDocRED + DWIE + SciERC
domains=("Communication" "Society" "Politics" "Internet" "Human_behavior" "Government" "Entertainment" "Energy" "Academic_disciplines" "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge" "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Business" "Culture" "Economy")
# ReDocRED + DWIE + SciERC
#domains=("ReDocRED")
#domains=("Human_behavior" "Government" "Entertainment" "Energy" "Academic_disciplines" "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge" "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Business" "Culture" "Economy")

for domain in "${domains[@]}"; do
    output_dir="/scratch/IE/Results/${domain}/RE/"
    mkdir -p "${output_dir}"

    CUDA_VISIBLE_DEVICES=0,1,2,3 python /scratch/zhangshuyi/IE/MMUIE/DocUIE/src/inference.py \
        --stage sft \
        --model_name_or_path '/share/nlp/share/plm/Qwen3-8B' \
        --checkpoint_dir '/scratch/IE/ck/qwen3-8b-scratch-three/checkpoint-8364' \
        --model_name 'qwen3' \
        --template 'qwen3' \
        --language 'en' \
        --do_predict \
        --input_file "/scratch/IE/Data/MMUIE/${domain}/RE/test_split8_withPre_annotated.json" \
        --output_file "${output_dir}/qwen3_8b_scratch_three.json" \
        --finetuning_type lora \
        --output_dir 'lora/test' \
        --predict_with_generate \
        --cutoff_len 16000 \
        --bf16 \
        --max_new_tokens 6000 \
        --load_best_model_at_end False
done

#domains=("Communication" "Society" "Politics" "Internet" "Human_behavior" "Government" "Entertainment" "Energy" "Academic_disciplines" "Education" "Engineering" "Food_and_drink" "Geography" "Health" "History" "Humanities" "Information" "Knowledge" "Language" "Law" "Life" "Mathematics" "Military" "Nature" "People" "Philosophy" "Religion" "Science" "Sports" "Technology" "Universe" "Business" "Culture" "Economy" "ReDocRED" "DWIE" "SciERC")
for domain in "${domains[@]}"; do
    output_dir="/scratch/IE/Results/${domain}/NER/"
    mkdir -p "${output_dir}"

    CUDA_VISIBLE_DEVICES=0,1,2,3 python /scratch/IE/MMUIE/DocUIE/src/inference.py \
        --stage sft \
        --model_name_or_path '/share/nlp/share/plm/Qwen3-8B' \
        --checkpoint_dir '/scratch/IE/ck/qwen3-8b-scratch-three/checkpoint-8364' \
        --model_name 'qwen3' \
        --template 'qwen3' \
        --language 'en' \
        --do_predict \
        --input_file "/scratch/IE/Data/MMUIE/${domain}/NER/test_split8.json" \
        --output_file "${output_dir}/qwen3_8b_scratch_three.json" \
        --finetuning_type lora \
        --output_dir 'lora/test' \
        --predict_with_generate \
        --cutoff_len 16000 \
        --bf16 \
        --max_new_tokens 6000 \
        --load_best_model_at_end False
done