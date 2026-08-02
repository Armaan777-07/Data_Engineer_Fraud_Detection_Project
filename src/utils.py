import pandas as pd

def preprocess_input(data, columns):
    df = pd.DataFrame([data])

    df = pd.get_dummies(df)

    # Add missing columns
    for col in columns:
        if col not in df.columns:
            df[col] = 0

    # Ensure correct order
    df = df[columns]

    return df