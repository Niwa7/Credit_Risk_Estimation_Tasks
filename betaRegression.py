import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from statsmodels.othermod.betareg import BetaModel

df_lgd = pd.read_csv('DataLGD.csv')
print(f"Loaded DataLGD.csv: {df_lgd.shape}")
print(df_lgd.head())

train_df, test_df = train_test_split(df_lgd, test_size=0.2, random_state=285)

formula = 'LGD ~ LTV + Secured + Seniority + Macro_Downturn'
beta_model = BetaModel.from_formula(formula, data=train_df)
beta_res = beta_model.fit()

print("\n", beta_res.summary())


phi_hat = np.exp(beta_res.params['precision'])
print(f"\nEstimated precision phi = {phi_hat:.4f}")
pred_lgd = beta_res.predict(test_df, which='mean')
pred_var = pred_lgd * (1.0 - pred_lgd) / (1.0 + phi_hat)
realized_lgd = test_df['LGD']

rmse = root_mean_squared_error(realized_lgd, pred_lgd)
mae = mean_absolute_error(realized_lgd, pred_lgd)
corr = np.corrcoef(pred_lgd, realized_lgd)[0, 1]
print(f"\nRMSE: {rmse:.4f} | MAE: {mae:.4f}")

plt.figure(figsize=(8, 5))
plt.hist(realized_lgd, bins=30, density=True, alpha=0.5, color='steelblue',
         edgecolor='black', label=f'Realized LGD (Mean = {realized_lgd.mean()*100:.2f}%)')
plt.hist(pred_lgd, bins=30, density=True, alpha=0.55, color='darkorange',
         edgecolor='black', label=f'Predicted LGD (Mean = {pred_lgd.mean()*100:.2f}%)')
plt.title("Realized vs. Predicted LGD Distribution (Test Set)")
plt.xlabel("LGD")
plt.ylabel("Density")
plt.xlim(0, 1)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
