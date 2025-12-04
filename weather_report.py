import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

input_csv = "weather_data.csv"

try:
    df = pd.read_csv(input_csv)
    print("Weather file loaded successfully.")
except FileNotFoundError:
    print("Error: weather_data.csv not found in this folder.")
    raise SystemExit

print("\n--- First Rows ---")
print(df.head())

print("\n--- Data Info ---")
print(df.info())

print("\n--- Basic Description ---")
print(df.describe())

# ensure date is datetime
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

# fill numeric NaNs, if any
num_cols = df.select_dtypes(include=["float64", "int64"]).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].mean())

# keep main columns
wanted = ["date", "temperature", "rainfall", "humidity"]
present = [c for c in wanted if c in df.columns]
df = df[present]

print("\n--- Cleaned Data Sample ---")
print(df.head())

# temperature stats
temps = df["temperature"].to_numpy()
print("\n--- Temperature Statistics ---")
print("Mean      :", float(np.mean(temps)))
print("Minimum   :", float(np.min(temps)))
print("Maximum   :", float(np.max(temps)))
print("Std. Dev. :", float(np.std(temps)))

# add month column
df["month"] = df["date"].dt.month

# 1) daily temperature line plot
plt.figure(figsize=(10, 5))
plt.plot(df["date"], df["temperature"])
plt.title("Daily Temperature Trend")
plt.xlabel("Date")
plt.ylabel("Temperature")
plt.tight_layout()
plt.savefig("daily_temperature.png")
plt.close()

# 2) monthly rainfall bar chart
if "rainfall" in df.columns:
    monthly_rain = df.groupby("month")["rainfall"].sum()
    plt.figure(figsize=(8, 5))
    plt.bar(monthly_rain.index, monthly_rain.values)
    plt.title("Monthly Rainfall")
    plt.xlabel("Month")
    plt.ylabel("Total Rainfall")
    plt.tight_layout()
    plt.savefig("monthly_rainfall.png")
    plt.close()

# 3) humidity vs temperature scatter
if "humidity" in df.columns:
    plt.figure(figsize=(7, 5))
    plt.scatter(df["temperature"], df["humidity"])
    plt.title("Humidity vs Temperature")
    plt.xlabel("Temperature")
    plt.ylabel("Humidity")
    plt.tight_layout()
    plt.savefig("temp_vs_humidity.png")
    plt.close()

# 4) combined subplot
fig, ax = plt.subplots(2, 1, figsize=(10, 8))
ax[0].plot(df["date"], df["temperature"])
ax[0].set_title("Temperature Trend")

if "humidity" in df.columns:
    ax[1].scatter(df["date"], df["humidity"])
    ax[1].set_title("Humidity Over Time")

plt.tight_layout()
plt.savefig("combined_plot.png")
plt.close()

# monthly summary table
month_summary = df.groupby("month").agg({
    "temperature": ["mean", "min", "max"],
    "rainfall": "sum",
    "humidity": "mean"
})

print("\n--- Monthly Summary ---")
print(month_summary)

# export cleaned data & summary
df.to_csv("cleaned_weather_data.csv", index=False)

with open("summary_report.txt", "w") as f:
    f.write("Weather Data Summary Report\n")
    f.write("---------------------------\n\n")
    f.write(str(month_summary))
    f.write("\n\nKey Observations:\n")
    f.write("- Temperature varies across days and months.\n")
    f.write("- Rainfall totals show the wetter and drier periods.\n")
    f.write("- Humidity relation can be checked in the scatter plot.\n")

print("\nCleaned data saved as cleaned_weather_data.csv")
print("Summary report saved as summary_report.txt")
print("Plots saved as: daily_temperature.png, monthly_rainfall.png,")
print("               temp_vs_humidity.png, combined_plot.png")
print("\nProject completed!")
