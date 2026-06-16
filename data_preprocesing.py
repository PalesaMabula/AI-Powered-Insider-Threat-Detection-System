import os
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
warnings.filterwarnings("ignore")

os.makedirs("eda_plots", exist_ok=True)


def load_and_prepare():

    print("Loading dataset...")
    df = pd.read_csv("insider_threat_clean_dataset.csv")
    #print(df.shape)

    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "No missing values found.")
    df.fillna(0, inplace=True)

    
    encoder = LabelEncoder()
    df["employee_department"]     = encoder.fit_transform(df["employee_department"].astype(str))
    df["employee_campus"]         = encoder.fit_transform(df["employee_campus"].astype(str))
    df["employee_position"]       = encoder.fit_transform(df["employee_position"].astype(str))
    df["employee_origin_country"] = encoder.fit_transform(df["employee_origin_country"].astype(str))
    
    counts = df["is_malicious"].value_counts()
    plt.figure(figsize=(5, 4))
    plt.bar(["Normal", "Malicious"], counts.values, color=["blue", "red"])
    plt.title("Class Distribution")
    plt.ylabel("Count")
    for i, v in enumerate(counts.values):
        plt.text(i, v + 100, str(v))
    plt.savefig("eda_plots/class_distribution.png")
    plt.close()
    
    
    # selected features 10 features 
    features = [
        "total_files_burned","burned_from_other","total_printed_pages","num_printed_pages_off_hours","num_entries","num_unique_campus","employee_position","employee_department","employee_seniority_years","employee_classification",
    ]

    x = df[features]
    y = df["is_malicious"]

    # split — 70% train, 15% val, 15% test
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=42, stratify=y
    )
   
    print(y_train.value_counts())

    # SMOTE applied to training data only
    smote = SMOTE(random_state=42)
    x_train, y_train = smote.fit_resample(x_train, y_train)
    print(" SMOTE is applied here :")
    print(pd.Series(y_train).value_counts())

   
    x_val, x_test, y_val, y_test = train_test_split(
        x_test, y_test, test_size=0.5, random_state=42
    )

    print(f"\nTrain: {x_train.shape} | Validation: {x_val.shape} | Test: {x_test.shape}")

    return x_train, x_val, x_test, y_train, y_val, y_test, features



if __name__ == "__main__":
    load_and_prepare()
    