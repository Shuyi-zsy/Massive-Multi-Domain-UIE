#!/bin/bash
#SBATCH -J ie_three_datasets
#SBATCH -o ./msg_out/qwen3_8b_finetune.out
#SBATCH -p HGX,DGX
#SBATCH --qos=lv0b
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 48:00:00
#SBATCH --gres=gpu:4
#SBATCH --mem=256G
#SBATCH --account=research

module add cuda11.8/toolkit/11.8.0

export HF_HOME="/scratch/.cache/hf_home"
export HF_DATASETS_CACHE="/scratch/.cache/huggingface/datasets"
export TMPDIR="/scratch/.cache/tmp"
export TEMP="/scratch/.cache/tmp"
export TMP="/scratch/.cache/tmp"

mkdir -p $HF_HOME $HF_DATASETS_CACHE $TMPDIR

declare -a gradient_accumulation_steps=(4)
declare -a num_train_epochs=(2)
declare -a learning_rates=(1e-4)
declare -a max_grad_norms=(0.5)
declare -a lora_rs=(16)
declare -a lora_alphas=(32)
declare -a lora_dropouts=(0.05)

domains=("all_continue_1")  # all means mix all domians data
# domain="Society"

for domain in "${domains[@]}"; do
    for grad_acc_steps in "${gradient_accumulation_steps[@]}"; do
        for num_epochs in "${num_train_epochs[@]}"; do
            for learning_rate in "${learning_rates[@]}"; do
                for max_grad_norm in "${max_grad_norms[@]}"; do
                    for lora_r in "${lora_rs[@]}"; do
                        for lora_alpha in "${lora_alphas[@]}"; do
                            for lora_dropout in "${lora_dropouts[@]}"; do

                                output_dir="/scratch/zhangshuyi/IE/ck/qwen3-8b-scratch-${domain}"
                                mkdir -p ${output_dir}

                                CUDA_VISIBLE_DEVICES="0,1,2,3" torchrun --nproc_per_node=4 --master_port=1423 /scratch/IE/MMUIE/DocUIE/src/finetune.py \
                                    --do_train \
                                    --do_eval \
                                    --overwrite_output_dir \
                                    --model_name_or_path '/share/nlp/share/plm/Qwen3-8B' \
                                    --checkpoint_dir '/scratch/IE/ck/qwen3-8b-scratch-all_continue/checkpoint-42400' \
                                    --stage 'sft' \
                                    --attn_implementation 'flash_attention_2' \
                                    --model_name 'qwen3' \
                                    --template 'qwen3' \
                                    --train_file "/scratch/IE/Data/MMUIE/train_split8_withPre_all.json" \
                                    --valid_file  "/scratch/IE/Data/MMUIE/dev_split8_withPre_all.json" \
                                    --val_set_size 100 \
                                    --output_dir=${output_dir} \
                                    --per_device_train_batch_size 1 \
                                    --per_device_eval_batch_size 1 \
                                    --gradient_accumulation_steps ${grad_acc_steps} \
                                    --preprocessing_num_workers 16 \
                                    --num_train_epochs ${num_epochs} \
                                    --learning_rate ${learning_rate} \
                                    --max_grad_norm ${max_grad_norm} \
                                    --optim 'adamw_torch' \
                                    --max_source_length 7000 \
                                    --cutoff_len 8000 \
                                    --max_target_length 3000 \
                                    --evaluation_strategy "epoch" \
                                    --save_strategy "epoch" \
                                    --save_total_limit 5 \
                                    --lora_r ${lora_r} \
                                    --lora_alpha ${lora_alpha} \
                                    --lora_dropout ${lora_dropout} \
                                    --bf16 \
                                    --run_name "qwen3-8b-scratch-${domain}" \
                                    --report_to 'wandb'

                            done
                        done
                    done
                done
            done
        done
    done
done