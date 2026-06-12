import pandas as pd

def load_data(path):
    df = pd.read_excel(path)
    return df


def clean_data(df):
    # Remove missing values
    df = df.dropna()

    # Keep only valid transactions
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]

    return df


def feature_engineering(df):
    # Total sales column
    df["TotalSales"] = df["Quantity"] * df["UnitPrice"]

    # Convert date
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    return df


def preprocess(path):
    df = load_data(path)
    df = clean_data(df)
    df = feature_engineering(df)
    return df


# test run
if __name__ == "__main__":
    data_path = "../data/raw/online_retail.xlsx"
    df = preprocess(data_path)
    print(df.head())
    print("Shape:", df.shape)