import pandas as pd
import datetime as dt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def build_rfm(df):

    snapshot_date = df["InvoiceDate"].max() + dt.timedelta(days=1)

    rfm = df.groupby("CustomerID").agg({
        "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
        "InvoiceNo": "count",
        "TotalSales": "sum"
    })

    rfm.columns = ["Recency", "Frequency", "Monetary"]

    return rfm


def train_kmeans(rfm, clusters=4):

    scaler = StandardScaler()

    scaled_rfm = scaler.fit_transform(
        rfm[["Recency", "Frequency", "Monetary"]]
    )

    model = KMeans(
        n_clusters=clusters,
        random_state=42
    )

    rfm["Cluster"] = model.fit_predict(
        scaled_rfm
    )

    score = silhouette_score(
        scaled_rfm,
        rfm["Cluster"]
    )

    print("Silhouette Score:", score)

    return rfm, model


def save_rfm(rfm, path="../models/rfm.csv"):
    rfm.to_csv(path)
    print("RFM saved at:", path)


if __name__ == "__main__":

    from preprocessing import preprocess

    df = preprocess("../data/raw/online_retail.xlsx")

    rfm = build_rfm(df)

    rfm, model = train_kmeans(rfm)

    save_rfm(rfm)

    print(rfm.head())