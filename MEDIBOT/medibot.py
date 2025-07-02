import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import warnings
import spacy
from fuzzywuzzy import fuzz
warnings.filterwarnings('ignore')

class ComprehensiveMedicalDataset(Dataset):
    def __init__(self, data_path: str = 'AI_SET_3.csv'):
        self.data = pd.read_csv(data_path)
        self.preprocess()
        
    def preprocess(self):
        self.le = LabelEncoder()
        self.data['prognosis'] = self.le.fit_transform(self.data['prognosis'])
        self.data.fillna(0, inplace=True)
        self.features = self.data.drop('prognosis', axis=1)
        self.labels = self.data['prognosis']
        self.scaler = StandardScaler()
        self.features_scaled = self.scaler.fit_transform(self.features)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.features_scaled[idx]), self.labels[idx]

class FeedForwardNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(FeedForwardNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return F.log_softmax(x, dim=1)

class Medibot:
    def __init__(self):
        self.dataset = ComprehensiveMedicalDataset()
        self.ffn_model = None
        self.confidence_threshold = 0.7
        self.nlp = spacy.load('en_core_web_sm')
        self.conversation_history = []
        self.symptom_list = list(self.dataset.features.columns)
    
    def initialize(self):
        print("Initializing Medibot...")
        self._train_ffn()
        print("Initialization complete!")
    
    def _train_ffn(self):
        train_loader = DataLoader(self.dataset, batch_size=32, shuffle=True)
        
        input_size = self.dataset.features.shape[1]
        hidden_size = 128
        output_size = len(np.unique(self.dataset.labels))
        self.ffn_model = FeedForwardNet(input_size, hidden_size, output_size)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.ffn_model.parameters(), lr=0.001)
        
        epochs = 100
        for epoch in range(epochs):
            for batch_features, batch_labels in train_loader:
                optimizer.zero_grad()
                outputs = self.ffn_model(batch_features)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
        
        self.ffn_model.eval()
    
    def predict_disease(self, symptoms):
        input_data = np.zeros(len(self.symptom_list))
        for symptom in symptoms:
            if symptom in self.symptom_list:
                input_data[self.symptom_list.index(symptom)] = 1
        
        input_data = self.dataset.scaler.transform([input_data])
        input_tensor = torch.FloatTensor(input_data)
        
        with torch.no_grad():
            output = self.ffn_model(input_tensor)
            confidence, predicted = torch.max(F.softmax(output, dim=1), 1)
        
        disease_idx = predicted.item()
        confidence = confidence.item()
        
        disease_name = self.dataset.le.inverse_transform([disease_idx])[0]
        
        return disease_name, confidence
    
    def extract_symptoms(self, user_input: str) -> list:
        doc = self.nlp(user_input.lower())
        extracted_symptoms = []
        
        for token in doc:
            for symptom in self.symptom_list:
                if fuzz.ratio(token.text, symptom.replace('_', ' ')) > 80:
                    extracted_symptoms.append(symptom)
        
        return list(set(extracted_symptoms))
    
    def process_input(self, user_input: str) -> str:
        self.conversation_history.append(("User", user_input))
        symptoms = self.extract_symptoms(user_input)
        
        if not symptoms:
            response = "I couldn't identify any specific symptoms. Could you please describe how you're feeling in more detail? For example, do you have any pain, fever, or other discomfort?"
        else:
            predicted_disease, confidence = self.predict_disease(symptoms)
            
            response = f"I understand you're experiencing {', '.join(symptoms)}. "
            
            if confidence >= self.confidence_threshold:
                response += f"Based on these symptoms, it's possible you might have {predicted_disease}. "
                response += f"My confidence in this prediction is {confidence * 100:.2f}%. "
            else:
                response += "I'm not confident enough to suggest a specific condition based on these symptoms alone. "
            
            response += "Please keep in mind that this is not a definitive diagnosis. "
            response += "It's important to consult with a healthcare professional for an accurate assessment and proper medical advice. "
            
            if len(symptoms) < 3:
                additional_symptoms = [s.replace('_', ' ') for s in self.symptom_list if s not in symptoms][:3]
                response += f"To help me provide a more accurate assessment, could you tell me if you're experiencing any of these symptoms: {', '.join(additional_symptoms)}?"
        
        self.conversation_history.append(("Medibot", response))
        return response

    def get_conversation_summary(self):
        summary = "Conversation Summary:\n"
        for speaker, message in self.conversation_history:
            summary += f"{speaker}: {message}\n"
        return summary

def main():
    medibot = Medibot()
    medibot.initialize()
    
    print("Medibot: Hello! I'm your virtual healthcare assistant. How can I help you today?")
    
    while True:
        user_input = input("You: ")
        
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("Medibot: Thank you for using our service. Here's a summary of our conversation:")
            print(medibot.get_conversation_summary())
            print("Medibot: Take care! Goodbye!")
            break
            
        response = medibot.process_input(user_input)
        print("Medibot:", response)

if __name__ == "__main__":
    main()