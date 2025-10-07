from scipy.stats import norm

mu_X = 650
sigma_X = 15.69

z1_X = (610 - mu_X) / sigma_X
z2_X = (625 - mu_X) / sigma_X

P_X_610_to_625 = norm.cdf(z2_X) - norm.cdf(z1_X)
print(P_X_610_to_625)
mu_Y = 350
sigma_Y = 16.97

z_Y = (684 - mu_Y) / sigma_Y

P_Y_geq_685 = 1 - norm.cdf(z_Y)
print(P_Y_geq_685)

