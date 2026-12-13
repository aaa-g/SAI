# SAI: Symbolic Artificial Intelligence
# version = "0.2"
import random

mode = "deterministic"

def set_mode(new_mode): # Set the sampling mode to deterministic or random
    global mode
    if new_mode in ["deterministic", "random"]:
        mode = new_mode
    else:
        raise ValueError("Mode must be 'deterministic' or 'random'.")

def choice(options): # Pick an item from a list
    global mode
    if (mode == "deterministic"):
        return options[0] # Always return the first item in deterministic mode
    if (mode == "random"):
        return random.choice(options)
    else:
        raise ValueError("Mode must be 'deterministic' or 'random'.")

# Classifiers

GREETINGS = ["hi", "hello", "greetings", "salutations"]
FAREWELLS = ["bye", "goodbye", "farewell", "sayonara"]
WELL_BEING_QUESTIONS = ["how are you", "what's up", "hru"]

CLASSIFICATIONS = [GREETINGS, FAREWELLS, WELL_BEING_QUESTIONS]

def tokenize(text:str): # tokenize text at the word level
    tokens = text.strip().lower().split()
    return tokens

def clean_token(token:str): # map a raw token to its class tag, preserving order
    for classification in CLASSIFICATIONS:
        if token in classification:
            return f"<{classification[0].upper()}>"
    return token

class Synth: # the response synthetizer
    def __init__(self):
        self.name = "synthetizer"

    def compute(self, tokens): # generate a response
        GREETINGS_ANSWER = "NO"
        # ...
        response_tokens = []
        for token in tokens:
            if (token in GREETINGS) and (GREETINGS_ANSWER != "YES"):
                GREETINGS_ANSWER = "YES"
                response_tokens.append(choice(GREETINGS))

        return "".join(response_tokens)


class SAI: # the sai system
    def __init__(self, mode):
        self.mode = mode
        set_mode(mode)
        self.version = "0.2"
        self.synth = Synth()

    def input(self, text:str): # enter text into the SAI system
        input_raw_tokens = tokenize(text)
        self.input_tokens = ['<|start|>', 'user', '<|message|>']
        for raw_token in input_raw_tokens:
            self.input_tokens.append(clean_token(raw_token))
        self.compute_input()

    def compute_input(self): # compute a response given the input entered into the model
        self.response = self.synth.compute(self.input_tokens)

    def read_response(self): # see the response for the last input
        return self.response

if __name__ == "__main__":
    sai = SAI(mode="deterministic")

    print("=== SAI ===")
    running = True
    while running:
        user_input = input("Enter a message (or 'q' to quit): ")
        if (user_input.strip().lower() == "q"):
            print("=== EOS ===")
            running = False
            break

        sai.input(user_input)
        response = sai.read_response()
        print(f"\nSAI: {response}")
