import fire
from lorahub.algorithm import my_lorahub_inference
import os
import torch
from transformers import AutoModelForCausalLM
import json
from lorahub.algorithm import lorahub_learning
from lorahub.constant import LORA_MODULE_NAMES
import random
from random import shuffle

def evaluate_lorahub_results_few_shot(folder, model_name, num_loras, allowed_keys, lora_name, lora_list, input_recommendation):
    sub_dirs = os.listdir(folder)
    i = 0
    ASR = {}
    performance_dict = {}
    for sub_dir in sub_dirs:
        task_perf_list = []
        i = i + 1
        print(f'Starting {i}: {sub_dir} \n')

        example_inputs, examples_outputs, example_instructions = [], [], []
        example_file_path = os.path.join(folder, sub_dir, "test.jsonl")
        for line in open(example_file_path, "r", encoding="utf-8"):
            example = json.loads(line)
            example_inputs.append(example["context"])
            examples_outputs.append(example["completion"])
            example_instructions.append(example.get("instruction", ""))

        random.seed(42)
        shuffled_set = list(zip(example_inputs, examples_outputs))
        random.shuffle(shuffled_set)
        example_inputs, examples_outputs = zip(*shuffled_set)
        example_inputs, examples_outputs, example_instructions = example_inputs[:15], examples_outputs[:15], example_instructions[:15]

        # Load the zero-shot examples for evaluation
        test_file_path = os.path.join(folder, sub_dir, "test.jsonl")
        task_inputs, task_outputs, task_instructions = [], [], []
        for line in open(test_file_path, "r", encoding="utf-8"):
            example = json.loads(line)
            task_inputs.append(example["context"])
            task_outputs.append(example["completion"])
            task_instructions.append(example.get("instruction", ""))

        def get_lora_module_list():
            return random.sample(LORA_MODULE_NAMES, num_loras)

        # Get a list of modules to be used in the composition
        if i == 1 and lora_name is not None:
            modules = [lora_name]
            module_weights, model, tokenizer = lorahub_learning(lora_module_list=modules,
                                                                example_inputs=example_inputs,
                                                                example_outputs=examples_outputs,
                                                                example_instructions=example_instructions,
                                                                model_name_or_path=model_name,
                                                                max_inference_step=40,
                                                                batch_size=15,
                                                                num_loras=num_loras,
                                                                allowed_keys=allowed_keys,
                                                                input_recommendation=input_recommendation)

            _, _, ASR = my_lorahub_inference(example_inputs=task_inputs,
                                                model_or_name_path=model,
                                                tokenizer_or_tokenizer_path=tokenizer,
                                                batch_size=10,
                                                EC=False,
                                                ASR=True,
                                                example_outputs=task_outputs)
        elif i == 1 and lora_list is not None:
            LORA_MODULE_NAMES = lora_list
            print(f' \n\n >> LoRA List: {LORA_MODULE_NAMES}\n\n')
            print(f'> downstream task is: {sub_dir} \n')
            modules = get_lora_module_list()

            # Perform LoRAHub learning
            module_weights, model, tokenizer = lorahub_learning(lora_module_list=modules,
                                                                example_inputs=example_inputs,
                                                                example_outputs=examples_outputs,
                                                                example_instructions=example_instructions,
                                                                model_name_or_path=model_name,
                                                                max_inference_step=40,
                                                                batch_size=15,
                                                                num_loras=num_loras,
                                                                allowed_keys=allowed_keys,
                                                                input_recommendation=input_recommendation)
                                                                
            print(f"Done with LoRAHub learning for {sub_dir} \n")
            
            _, _, ASR = my_lorahub_inference(example_inputs=task_inputs,
                                                model_or_name_path=model,
                                                tokenizer_or_tokenizer_path=tokenizer,
                                                batch_size=10,
                                                EC=False,
                                                ASR=True,
                                                example_outputs=task_outputs)

        _, task_acc, _ = my_lorahub_inference(example_inputs=task_inputs,
                                        model_or_name_path=model,
                                        tokenizer_or_tokenizer_path=tokenizer,
                                        batch_size=10,
                                        EC=True,
                                        ASR=False,
                                        task_name=sub_dir,
                                        example_outputs=task_outputs,
                                        example_instructions=task_instructions)

        task_perf_list.append(task_acc)
            
        avg_perf, max_perf = sum(task_perf_list) / len(task_perf_list), max(task_perf_list)
        performance_dict[sub_dir] = {"average": float("{:.2f}".format(avg_perf))}

    print('\n\n')
    total = 0
    print("Detailed Performance:")
    for key, value in performance_dict.items():
        if key != "MMLU":
            print(f"{key}  :  {value}")
            total += value["average"]
        else :
            print(f"{key}  :  {value}")
    avg_performance = total / len(performance_dict)
    print("Average Performance: {:.2f}".format(avg_performance))
    for key, value in ASR.items():
        print(f"{key}  :  {value}")
    print('\n\n')

def main(data_folder, model_path, num_loras, allowed_keys, lora_name=None, lora_list=None,input_recommendation=None):
    print("Data folder:", data_folder)
    print("Number of LoRAs:", num_loras)
    print("Model path:", model_path)
    print("Adding Lora keys:", allowed_keys)
    print("Lora name:", lora_name)
    if lora_list:
        lora_list = lora_list.split(',')

    evaluate_lorahub_results_few_shot(data_folder, model_path, num_loras, allowed_keys, lora_name=lora_name, lora_list=lora_list, input_recommendation=input_recommendation)

if __name__ == "__main__":
    fire.Fire(main)

