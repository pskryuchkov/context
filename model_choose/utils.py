from pydantic import BaseModel
import yaml
from typing import Optional, List

class ChatConfig(BaseModel):
    models: Optional[List] = []

def load_config(config_path):
    with open(config_path, 'r') as file:
        config_data = yaml.safe_load(file) or {}
    return ChatConfig(**config_data)