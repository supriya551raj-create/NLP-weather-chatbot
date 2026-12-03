# NLP-weather-chatbot
AI-powered weather prediction chatbot using NLP, Random Forest, historical weather data, and voice interaction with Streamlit.
# 🌦️ WeatherGPT Lite – AI-Powered Weather Prediction Chatbot

WeatherGPT Lite is an AI-powered conversational weather prediction system developed using Python, Natural Language Processing (NLP), and Machine Learning. It allows users to ask weather-related questions, retrieve historical weather information, and obtain next-day weather predictions for 50 Indian cities.

The system combines NLP-based intent classification, Random Forest regression models, and a Streamlit interface with voice interaction capabilities.

## 🚀 Features

- Conversational weather question answering
- Next-day prediction of maximum and minimum temperature
- Rainfall, relative humidity, and wind-speed prediction
- Historical weather data retrieval
- NLP-based intent classification
- Voice input using speech recognition
- Text-to-speech responses
- Interactive Streamlit application

## 🧠 Machine Learning and NLP

**Weather Prediction**
- Random Forest Regression
- Lag-based features and rolling averages
- Cyclical month encoding
- Chronological model evaluation

**Natural Language Processing**
- TF-IDF Vectorization
- Logistic Regression
- Seven query intent categories
- 94.59% held-out classification accuracy

## 📊 Dataset

- 124,750 daily weather records
- 50 Indian cities
- Data coverage: January 2020 – October 2026
- Weather parameters include temperature, precipitation, humidity, and wind speed.

## 🛠️ Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Random Forest
- Streamlit
- SpeechRecognition
- gTTS
- Dill

## 📁 Project Structure

```text
WeatherGPT-Lite/
│
├── data/
│   ├── cities.csv
│   └── weather_daily.csv
│
├── app.py
├── weather_backend.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/YOUR-USERNAME/NLP-weather-chatbot.git
```

**2. Navigate to the project directory**

```bash
cd NLP-weather-chatbot
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

## 📈 Model Evaluation

The NLP intent classification model achieved 94.59% accuracy on the held-out test dataset.

Weather prediction models were evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Temperature and humidity predictions showed stronger performance, while rainfall and wind-speed predictions remain challenging.

## 🔮 Future Scope

- Integration with live weather APIs
- Improved rainfall prediction
- Extended multi-day forecasting
- Enhanced NLP capabilities
- Improved voice interaction

## 👨‍💻 Project Information

**Project:** WeatherGPT Lite  
**Domain:** Artificial Intelligence, Machine Learning and NLP  
**Framework:** Streamlit

---

*WeatherGPT Lite – Making weather prediction conversational through AI.*
