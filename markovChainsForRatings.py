import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)
states = ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC', 'D']
K = len(states)

P_true = np.array([
    # AAA     AA      A       BBB     BB      B       CCC     D
    [0.9081, 0.0833, 0.0068, 0.0006, 0.0012, 0.0000, 0.0000, 0.0000],  # AAA
    [0.0070, 0.9065, 0.0779, 0.0064, 0.0006, 0.0014, 0.0002, 0.0000],  # AA
    [0.0009, 0.0227, 0.9105, 0.0552, 0.0074, 0.0026, 0.0001, 0.0006],  # A
    [0.0002, 0.0033, 0.0595, 0.8693, 0.0530, 0.0117, 0.0012, 0.0018],  # BBB
    [0.0003, 0.0014, 0.0067, 0.0773, 0.8053, 0.0884, 0.0100, 0.0106],  # BB
    [0.0000, 0.0011, 0.0024, 0.0043, 0.0648, 0.8346, 0.0407, 0.0521],  # B
    [0.0022, 0.0000, 0.0022, 0.0130, 0.0238, 0.1124, 0.6486, 0.1978],  # CCC
    [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],  # D
])

assert np.all(P_true >= 0), "Transition probabilities must be non-negative."
assert np.allclose(P_true.sum(axis=1), 1.0), "Each row must sum to 1."

n_obligors = 20000
init_weights = np.array([0.05, 0.10, 0.20, 0.25, 0.20, 0.14, 0.06, 0.00])

start_ratings = np.random.choice(K, size=n_obligors, p=init_weights)
print(start_ratings)

cum_P = np.cumsum(P_true, axis=1)
cum_P[:, -1] = 1.0
print(cum_P.round(3))

u = np.random.rand(n_obligors, 1)
end_ratings = np.argmax(u < cum_P[start_ratings], axis=1)
print(cum_P[start_ratings].round(3))
print(end_ratings.round(3))

N_ij = np.zeros((K, K), dtype=int)
np.add.at(N_ij, (start_ratings, end_ratings), 1)
N_i = N_ij.sum(axis=1)

P_hat = np.zeros((K, K))
SE_hat = np.zeros((K, K))

for i in range(K - 1):
    P_hat[i, :] = N_ij[i, :] / N_i[i]
    SE_hat[i, :] = np.sqrt(P_hat[i, :] * (1.0 - P_hat[i, :]) / N_i[i])

P_hat[K - 1, K - 1] = 1.0

df_P_hat = pd.DataFrame(P_hat * 100, index=states, columns=states)
df_SE = pd.DataFrame(SE_hat * 100, index=states, columns=states)

print("=== Estimated 1-Year Transition Matrix P_hat (%) ===")
print(df_P_hat.round(2))

print("\n=== Standard Errors (%) ===")
print(df_SE.round(3))

max_err = np.max(np.abs(P_hat - P_true))
print(f"\nMax absolute error |P_hat - P_true|: {max_err * 100:.3f} percentage points")
