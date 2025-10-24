import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from serpapi import GoogleSearch

about_bot = {
    "About":"Hello! My name is Pluto. I'm an AI chatbot created and developed in Python.",
    "Working":"I use a machine learning feature called text classification. When you enter text, I try to predict the intent behind it and respond appropriately. In order to make my predictions accurate, I've been trained with a dataset that includes text examples of how humans naturally communicate and hence, I'm able to communicate with you by just classifying the intent behind your response — whether you're greeting me, asking me to solve a math problem, asking about me, or asking me a general question.",
    "Purpose":"The purpose behind my creation is to show the use of AI in our daily lives — whether it's talking to chatbots or automating your work, AI has revolutionized the history of mankind by mimicking human intelligence and creativity.",
    "Features":["I can predict the intent behind your response and respond appropriately", "I can solve math problems", "I can answer general questions", "I can tell you about myself"]
}
features = about_bot["Features"]
dataframe = pd.DataFrame(pd.read_excel("Dataset.xlsx"))
api = "60ed7aeb04410ee207e4181112ca0a0d29b121614299955dbd20a7f4b5bc73ac"

le = LabelEncoder()
tv = TfidfVectorizer()
cv = CountVectorizer()

X = tv.fit_transform(dataframe["text"])
y = le.fit_transform(dataframe["intent"])

model = MLPClassifier(hidden_layer_sizes=(256, 128, 64, 32), solver='adam',activation='relu', alpha=0.01)
model.fit(X, y)

while True:
    user_input = input("User: ")
    prediction = le.inverse_transform(model.predict(tv.transform([user_input])))
    if prediction == "greeting":
        print("Pluto: Hey, how may I help you today?")
        print()
    elif prediction == "solve_math":
        allowed_characters = "0123456789+-*/%()."
        math_expression = "".join([x for x in user_input if x in allowed_characters])
        try:
            print("Pluto: The result is", eval(math_expression))
            print()
        except ZeroDivisionError:
            print("Sorry, can't handle division by zero.")
            print()
    elif prediction == "about_bot":
        if "about" in user_input.lower():
            if "work" in user_input.lower():
                print("Pluto:", about_bot["Working"])
                print()
            elif "purpose" in user_input.lower():
                print("Pluto:", about_bot["Purpose"])
                print()
            elif "feature" in user_input.lower():
                print("Pluto:")
                print()
                for feature in features:
                    print(feature)
                print()
            else:
                print(about_bot["About"])
                print()
        elif "work" in user_input.lower():
            print("Pluto:", about_bot["Working"])
            print()
        elif "purpose" in user_input.lower():
            print("Pluto:", about_bot["Purpose"])
            print()
        elif "feature" in user_input.lower():
            print("Pluto: ")
            for i, feature in enumerate(features, start=1):
                print(f"{i}. {feature}")
            print()
        else:
            print("Pluto:", about_bot["About"], about_bot["Working"], about_bot["Purpose"])
            print()
    elif prediction == "general_question":
        params = {
            "engine":"google",
            "api_key":"60ed7aeb04410ee207e4181112ca0a0d29b121614299955dbd20a7f4b5bc73ac",
            "q":f"{user_input}"
        }
        search = GoogleSearch(params)
        response = search.get_dict()
        for result in response["organic_results"][:1]:
            print("Pluto:", result["snippet"])
            print()