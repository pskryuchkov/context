import os
import requests
import json
from random import choice
from utils import load_config

CONFIG_FILE = "chat_config.yaml"
STATS_FILE = "stats.json"
LLAMA_HOST = "http://127.0.0.1:11434"


class OllamaChat:
    def __init__(self, model_name, host):
        self.model_name = model_name
        self.host = host
        self.history = []
        self.messages_cn = 0

    def add_message(self, role, content):
        self.history.append({"role": role, "content": content})

    def stream_chat(self, prompt):
        self.add_message("user", prompt)
        self.messages_cn += 1

        url = f"{self.host}/api/chat"
        payload = {"model": self.model_name, "messages": self.history, "stream": True}

        full_response = ""
        try:
            with requests.post(url, json=payload, stream=True) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line:
                        result = json.loads(line)
                        chunk = result.get("message", {}).get("content", "")
                        print(chunk, end="", flush=True)
                        full_response += chunk

                        if result.get("done", False):
                            break
            print()
            self.add_message("assistant", full_response)
            return full_response

        except requests.exceptions.RequestException as e:
            error_msg = str(e)
            print(error_msg)
            return error_msg

    def get_history(self):
        return self.history

    def save_stats(self, stats_file):
        stats = {}
        if os.path.exists(stats_file):
            with open(stats_file, "r") as f:
                stats = json.load(f)
        if self.model_name in stats:
            stats[self.model_name].append(self.messages_cn)
        else:
            stats[self.model_name] = [self.messages_cn]

        with open(stats_file, "w") as f:
            json.dump(stats, f, indent=4)


if __name__ == "__main__":
    config = load_config(CONFIG_FILE)
    chat = OllamaChat(model_name=choice(config.models), host=LLAMA_HOST)

    while True:
        user_input = input("> ")
        if user_input.lower() == "q" or user_input.lower() == "й":
            chat.save_stats(STATS_FILE)
            break

        response = chat.stream_chat(user_input)
        print()
