import random
import json
import torch

import nltk
from nltk.stem.porter import PorterStemmer
stemmer = PorterStemmer()

def tokenize(sentence):
    return nltk.word_tokenize(sentence)

def stem(word):
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, all_words):
    tokenized_sentence = [stem(w) for w in tokenized_sentence]
    bag = [0]*len(all_words)
    for idx, w in enumerate(all_words):
        if w in tokenized_sentence:
            bag[idx] = 1
    return torch.tensor(bag, dtype=torch.float32)

data = torch.load("model.pth")

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]

class ChatNet(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ChatNet, self).__init__()
        self.l1 = torch.nn.Linear(input_size, hidden_size)
        self.l2 = torch.nn.Linear(hidden_size, hidden_size)
        self.l3 = torch.nn.Linear(hidden_size, output_size)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.relu(self.l1(x))
        x = self.relu(self.l2(x))
        x = self.l3(x)
        return x

model = ChatNet(input_size, hidden_size, output_size)
model.load_state_dict(data["model_state"])
model.eval()

with open("intents.json") as f:
    intents = json.load(f)

print("Chatbot is ready! Type 'quit' to exit.")

while True:
    sentence = input("You: ")
    if sentence.lower() == "quit":
        break

    X = bag_of_words(tokenize(sentence), all_words)
    output = model(X)
    _, predicted = torch.max(output, dim=0)
    tag = tags[predicted.item()]

    for intent in intents["intents"]:
        if tag == intent["tag"]:
            print("Bot:", random.choice(intent["responses"]))
