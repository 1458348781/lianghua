"""Date-grouped chronological holdout with purging of overlapping labels."""
def split_by_date(data, train_ratio=0.8):
    if "label_end_date" not in data:
        raise ValueError("数据缺少label_end_date，请重新构建数据集")
    dates = sorted(data["trade_date"].unique())
    if len(dates) < 5:
        raise ValueError("至少需要5个不同信号日期，不能用训练集冒充测试集")
    boundary = dates[min(len(dates) - 1, max(1, int(len(dates) * train_ratio)))]
    train = data[(data["trade_date"] < boundary) & (data["label_end_date"] < boundary)].copy()
    test = data[data["trade_date"] >= boundary].copy()
    if train.empty or test.empty:
        raise ValueError("去除重叠标签后训练或测试数据不足，请扩大日期范围")
    return train, test
