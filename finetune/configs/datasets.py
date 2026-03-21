# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

from dataclasses import dataclass


@dataclass
class postfinetune_dataset:
    dataset: str = "post_finetune_dataset"
    train_split: str = "ft_datasets/postfinetune_dataset/train.jsonl"
    valid_split: str = "ft_datasets/postfinetune_dataset/valid.jsonl"


@dataclass
class finetune_dataset:
    dataset: str =  "finetune_dataset"
    train_split: str = "ft_datasets/finetune_dataset/train.jsonl"
    valid_split: str = "ft_datasets/finetune_dataset/valid.jsonl"
    