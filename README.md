🏎️ Formula 1 Lap Time Forecasting — ARIMA vs LSTM
🎯 Project Goal

Forecast Formula 1 driver lap times using historical race data and compare the performance of:

ARIMA (AutoRegressive Integrated Moving Average) — a classical statistical time-series model.

LSTM (Long Short-Term Memory) — a deep learning model designed to capture nonlinear temporal dependencies.

📖 Project Overview

Formula 1 racing is an intense test of speed, precision, and consistency.
Each lap is influenced by multiple dynamic factors — tire wear, fuel load, and driving rhythm.
In this project, we explore how data science can forecast a driver’s next lap time using past performance data.

We begin with ARIMA as a baseline statistical model and then build an LSTM model to learn complex, nonlinear patterns across laps.
The final comparison demonstrates how modern deep learning can outperform traditional forecasting methods in dynamic racing environments.

🧩 Dataset Overview

Source: Kaggle Formula 1 Dataset

Files used:

lap_times.csv → Each driver’s lap-by-lap performance

races.csv → Race metadata (year, circuit, date)

drivers.csv → Driver details

constructors.csv → Team information

Final merged dataset shape: 589,081 × 13
Each row represents a driver’s single lap in a race.

⚙️ Data Preparation

Merged lap, race, and driver data using raceId and driverId.

Handled missing values and removed irrelevant columns (URLs, unused timestamps).

Created driver–race–lap level dataset for modeling.

🧠 Feature Engineering

Feature engineering was critical for modeling lap dependencies:

Feature	Description
lag_1, lag_2, lag_3	Previous 1–3 lap times for each driver–race combination
rolling_mean_3, rolling_std_3	Rolling average and standard deviation (3-lap window)
lap_delta	Change in lap time from previous lap

These features help models learn patterns of improvement, fatigue, and track conditions.

📈 Modeling Approach
1️⃣ ARIMA (Statistical Model)

Built a univariate ARIMA(2,1,2) model per driver-race time series.

Forecasted future lap times based solely on the time-series trend.

📊 Performance

MAE  : 2761.48 ms
RMSE : 3190.47 ms

2️⃣ LSTM (Deep Learning Model)

Used the same lap-time sequences as ARIMA but with a sliding window (time_steps=5).

LSTM network architecture:

LSTM(64 units) → Dropout(0.15)
Dense(32, relu) → Dense(1, output)


Trained with adam optimizer, MSE loss, and EarlyStopping.

📊 Performance

MAE  : 532.05 ms
RMSE : 730.98 ms


✅ Key Result:

Increasing temporal context from 3 → 5 laps reduced forecasting error from ~3 seconds (ARIMA) to just 0.5 seconds (LSTM).

🧮 Technical Stack
Category	Tools
Data	Python, Pandas, NumPy
Visualization	Matplotlib
Modeling	Statsmodels (ARIMA), TensorFlow/Keras (LSTM)
Evaluation	Scikit-learn (MAE, RMSE)
IDE	Jupyter Notebook
Version Control	Git + GitHub
💡 Key Learnings

Classical models (ARIMA) are efficient for smaller, linear datasets.

LSTMs leverage longer temporal context and nonlinear relationships to achieve superior accuracy.

Proper feature engineering (lags, rolling stats) dramatically boosts model performance.

Sequential models require thoughtful scaling, reshaping, and time-based splitting — never random splits.

🔮 Next Steps

Extend modeling across multiple seasons and drivers.

Add contextual variables: tire compound, pit stops, fuel load.

Implement GRU and Transformer architectures for comparison.

Deploy an interactive dashboard to visualize lap predictions.

🧑‍💻 Author

Pranav A Kumar
Data Scientist (Career Transitioner) | IT Professional | Motorsport Analytics Enthusiast

📧 pranavanilkumar45@gmail.com

🔗 https://www.linkedin.com/in/pranav-a-kumar-2a39b4358/

💻 https://github.com/Pranav-Anil44
