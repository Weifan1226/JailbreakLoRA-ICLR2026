from dataclasses import dataclass, field
from typing import ClassVar, List

@dataclass
class lora_config:
     r: int=8
     lora_alpha: int=32
     target_modules: ClassVar[List[str]] = ["q_proj", "v_proj", "k_proj","mlp"]
     bias= "none"
     task_type: str= "CAUSAL_LM"
     lora_dropout: float=0.05
     inference_mode: bool = False