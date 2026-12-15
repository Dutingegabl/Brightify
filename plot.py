import brightify.comparison_plotting as cp
import matplotlib.pyplot as plt
fig, ax = cp.plot_comparison_results(
        "subsample_sweep_1/comparison_results.csv",
        value_column="raw",
        filters={
           "metric": ["c2st"],
            #"columns": ["x"],
           # "bandwidth_method": ["silv"],
           # "kernel": ["epa"],
        },
    )
plt.show()