# calucalte correlation of variance
import numpy as np

def calculate_variance_stats(data):
    mean = np.mean(data)
    std_dev = np.std(data)
    return (std_dev / mean) * 100


if __name__ == "__main__":
    # Example data
    # data = [10, 12, 23, 23, 16, 23, 21, 16]
    # data = "0.764075067	0.1664445432	0.2457757296	0.2762827413	0.1048292108	0.2200165426	0.1721258831	0.06557377049	0.05836575875	0.3162393162	0.03333333333	0.05284552846	0.1308411215	0.03100775194	0	0	0.007575757576	0.1416666667	0.008771929825	0".split("\t")
    # data = "0.8949147969	0.09303561935	0.46423271	0.4129599121	0.4671088999".split("\t")
    data = "0.9087745464	0.5540540541	0.7153729072	0.8104575163	0.5897435897	0.7619047619	0.4927536232".split("\t")
    data = list(map(float, data))
    variance_stats = calculate_variance_stats(data)
    print(f"Variance Stats: {variance_stats:.2f}%")