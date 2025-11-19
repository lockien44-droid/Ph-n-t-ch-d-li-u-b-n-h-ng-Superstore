
#  PHÂN TÍCH DỮ LIỆU SUPERSTORE - KAGGLE
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def load_data(path="Superstore.csv"):
    """
    Đọc file CSV, trả về DataFrame.
    Nếu lỗi encoding thì đổi encoding lại cho phù hợp.
    """
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin1")
    return df

def basic_eda(df):
    print("\n===== 5 dòng đầu =====")
    print(df.head())

    print("\n===== Thông tin cột =====")
    print(df.info())

    print("\n===== Mô tả số liệu =====")
    print(df.describe())

    print("\n===== Số lượng null mỗi cột =====")
    print(df.isna().sum())

def preprocess(df):
    # Chuyển kiểu ngày (dữ liệu đang lẫn cả dd/mm và mm/dd)
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="mixed")
    if "Ship Date" in df.columns:
        df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="mixed")

    # Tạo cột Year, Month, YearMonth
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["YearMonth"] = df["Order Date"].dt.to_period("M").astype(str)

    # Tạo cột Revenue = Sales * (1 - Discount) nếu có discount
    if "Discount" in df.columns:
        df["Revenue"] = df["Sales"] * (1 - df["Discount"])
    else:
        df["Revenue"] = df["Sales"]

    df = df.dropna(subset=["Sales", "Revenue"])
    return df

# VẼ BIỂU ĐỒ PHÂN TÍCH

def plot_revenue_by_category(df):
    rev_cat = df.groupby("Category")["Revenue"].sum().sort_values(ascending=False)

    plt.figure()
    rev_cat.plot(kind="bar")
    plt.title("Doanh thu theo Category")
    plt.xlabel("Category")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.show()


def plot_revenue_by_region(df):
    if "Region" not in df.columns:
        print("Không có cột Region trong dataset.")
        return

    rev_region = df.groupby("Region")["Revenue"].sum().sort_values(ascending=False)

    plt.figure()
    rev_region.plot(kind="bar")
    plt.title("Doanh thu theo Region")
    plt.xlabel("Region")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.show()


def plot_top_products(df, top_n=10):
    if "Sub-Category" not in df.columns:
        print("Không có cột Sub-Category trong dataset.")
        return

    top_products = (
        df.groupby("Sub-Category")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
    )

    plt.figure()
    top_products.plot(kind="bar")
    plt.title(f"Top {top_n} sản phẩm theo doanh thu")
    plt.xlabel("Sub-Category")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.show()


def plot_revenue_over_time(df):
    rev_time = (
        df.groupby("YearMonth")["Revenue"]
        .sum()
        .sort_values()
    )

    plt.figure()
    rev_time.plot(kind="line", marker="o")
    plt.title("Doanh thu theo thời gian (Year-Month)")
    plt.xlabel("Thời gian")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# XÂY DỰNG MÔ HÌNH DỰ ĐOÁN LỢI NHUẬN (PROFIT)
def build_model(df):
    # Chọn cột features
    feature_cols = []

    # Numeric
    for col in ["Sales", "Quantity", "Discount"]:
        if col in df.columns:
            feature_cols.append(col)

    # Categorical
    cat_cols = []
    for col in ["Ship Mode", "Segment", "Category", "Region"]:
        if col in df.columns:
            cat_cols.append(col)

    if not feature_cols:
        print("Không có cột numeric phù hợp để train model.")
        return

    # Data dùng để dự đoán
    X = df[feature_cols + cat_cols].copy()

    # Đặt biến mục tiêu là Profit (không còn dùng Revenue nữa)
    if "Profit" not in df.columns:
        print("Không tìm thấy cột Profit trong dữ liệu.")
        return

    y = df["Profit"]

    # One-hot encoding cho cột dạng text
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    # Chia train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Khởi tạo & train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Dự đoán
    y_pred = model.predict(X_test)

    # Đánh giá
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n===== KẾT QUẢ MÔ HÌNH DỰ ĐOÁN PROFIT =====")
    print("RMSE:", rmse)
    print("R2  :", r2)

    return model, X_train.columns

# HÀM MAIN CHẠY TOÀN BỘ QUY TRÌNH

def main():
    #  Load
    df = load_data("Superstore/Sample - Superstore.csv")
    print("Số dòng, số cột:", df.shape)

    # EDA cơ bản
    basic_eda(df)

    #  Tiền xử lý & tạo cột mới
    df = preprocess(df)

    # Vẽ biểu đồ
    print("\nVẽ biểu đồ doanh thu theo Category...")
    plot_revenue_by_category(df)

    print("\nVẽ biểu đồ doanh thu theo Region...")
    plot_revenue_by_region(df)

    print("\nVẽ Top 10 sản phẩm doanh thu cao nhất...")
    plot_top_products(df, top_n=10)

    print("\nVẽ doanh thu theo thời gian...")
    plot_revenue_over_time(df)

 # Xây dựng mô hình dự đoán lợi nhuận
    build_model(df)
if __name__ == "__main__":
    main()

